"""One dated owner-word set for a work tree (BIBLE P1), read where its sources already are.

``governing_words_for_schedule`` passes addressed tree rows by value through ``origin_metadata``;
``work_words`` also shows held context and the room, origin and mark reads. Main's rows arrive by relay.
``task_owner_projection`` falls back through older task carriers after a task, never on a helper's start path.
A held place row's attribution comes from its current confirmation, not its former delivery; a press is an act.
``objective_author_line`` names the writer of the separate assignment. Nothing here calls a model.
"""
from __future__ import annotations

import contextlib
import logging
import pathlib
from functools import partial
from itertools import chain
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros.answer_facts import (
    AFTER_ANSWER, ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, OWNER_CARD_INPUT, OWNER_FORWARD, OWNER_PRESS, QUOTE_LINES, accepted_answer_stamp, answer_input_view,
    answer_limits_text, answered_card, answered_card_reply, answered_card_source,
    card_input, card_reference, card_reference_view, carried_form_reading, flat_answer_view,
    fuller_reading, has_living_card, is_answered_card, is_card_input_row as _card_input_row, preferred_form_reading, press_record,
    qualify_reconstructed_card_reference, retained_card_input, retained_reads_more,
    row_source, same_form_citation as _same_form_citation, selected_card_reading, submitted_fields_line,
    unrecorded_entry_input, unrecorded_form_key, with_answer_limits, word_spans,
)
from ouroboros.chat_references import accepted_work_card, reply_target as reply_target, selected_reply_target
from ouroboros.chat_uploads import retained_attachments_note as attachments_line
from ouroboros.delegated_owner_projection import (AUTHORED_SOURCE, CARD_FACTS, COPY_EVENT, COPY_WORDS, PEER_BODY_POINTER, REPLY_ADDRESS, REPLY_FACTS,
                                                  SPOKEN, WORK_CARD_REPLY, answered_in_brief, captured_reply_author, copy_facts, named_by_adjacency, named_parts, reply_context,
                                                  same_passage, unconfirmed_words, _carried_selection, _reply_bodies, _reply_body_key)
from ouroboros.recorded_text import display_text
from ouroboros.store import StoreError
from ouroboros.store_bindings import one_read
from ouroboros.owner_source import (
    SPEECH, WORD_CLOCK_FIELDS, conflicting_living_card_alias, exact_twin_mail_kind, held_twin, list_safety_reading,
    original_owner_ts, place_source_rows, read_held_answer, recognized_speech, safety_addressed_reading, safety_reading_id,
    same_answer_submission, same_corpus_answer, same_corpus_source as _same_corpus_source, word_clock_facts,
)
from ouroboros.owner_citation import cited_owner_basis as cited_owner_basis

log = logging.getLogger(__name__)

# The one list of corpus labels (``loop_messages._record_owner_directive``) that are my human's own input: their words,
# and ``OWNER_PRESS``, their press of an offered option without words (``answer_facts``): an act, counted, owed a reply
# and read by Safety's card check like their words, never cited or rendered as words (``OWNER_WORD_SOURCES``);
# ``place_owner``: their words from a place that a run cited for the work it started (``basis: cited``, verified by
# ``cited_owner_basis``); older records carry the same label from the retired host verdict.
OWNER_SOURCES = frozenset({"initial_user", "owner_mailbox", "owner_quiz_answer", "origin_message",
                           "owner_corpus", "direct_incoming", "place_owner", OWNER_PRESS, OWNER_CARD_INPUT, OWNER_FORWARD})
OWNER_WORD_SOURCES = OWNER_SOURCES - {OWNER_PRESS, OWNER_CARD_INPUT, OWNER_FORWARD}
# A place event from an account its place confirms as my human's: their words, said where others can hear. Provenance
# only (outside ``OWNER_SOURCES``): whom they are for, and whether they ask me for work, is my reading; an order exists
# only where I cite them and the host verifies the bytes.
PLACE_CONFIRMED = "place_confirmed"
# A schedule's text, beside my human's words and never theirs: each field of it (its objective, its context) under the
# supplier the host recorded for that field and when (``objective_author``/``context_author``, written only by the
# schedule writers in ``supervisor/schedule_lifecycle.py``). Text that came through the Schedules API
# (``POST /api/schedules``: the owner's CLI, or any program holding that access) is the work's assignment and its
# conditions, not my human's personal word, and gives no permission only they can give. Corpus items carry it by value
# (outside ``OWNER_SOURCES``) and ``SCHEDULE_FIELD`` hands the run's items to every helper it schedules.
SCHEDULE_TEXT = "schedule_text"
SCHEDULE_FIELD = "governing_schedule_text"
PRIOR_ASSIGNMENT_SOURCE = "prior_assignment_source"
# A schedule item's typed ids, each a string when present (``scheduled_text_items``).
SCHEDULE_ITEM_IDS = ("schedule_id", "field", "supplier", "supplier_task_id", "supplied_at")
_TEXT_AUTHOR_KEYS = (("objective", "objective_author"), ("context", "context_author"))
CITED = "cited"
FIELD, ABSENT_FIELD = "governing_owner_words", "governing_owner_words_absent"
# Beside either in a helper's record, only where there is one: a host line by row digest for each message to the tree
# whose author its holder could not tell (``tree_gaps``), by value and inherited like the words, never one of them.
GAPS_FIELD = "governing_owner_words_gaps"
# A session task's record alone, read by its work order only (never inherited, carried or read by a Safety check):
# what ``_live_words`` read at its scheduling, the rows by value and the lines of what could not be read (``[]``: all of
# it was). The keys a record holds tell which heading and frame its order launched with (``_launched_frame`` there).
ROOM_FIELD, ROOM_GAPS_FIELD = "work_order_room_words", "work_order_room_gaps"
NOT_RECORDED = "not_recorded"
REPLY_TARGET = "reply_target"  # the message my human replied to: its author's words beside theirs, never theirs
UNREAD_TARGET = "(its words are not carried here; this address reads them)"
# A place connector names the replied message by its platform id alone: nothing the host stores answers to it.
UNREAD_PLATFORM = "(its words are not carried: the connector named only its platform message id, no host address)"
_RUN_ORIGIN_MARKERS = ("initiator", "source", "task_type")
_ANNOTATED_ACTS = frozenset({"promote_chat_to_task", "route_to_project", "steer_task", "mailbox_delivery"})
_ANNOTATED_STATUSES = frozenset({"scheduled", "delivered", "read", "unanswered"})  # #5099: still delivered
_ORIGIN = " from task {root}"
# One heading for every audience (a work order's titles are upper-case); ``root``: a project root's sealed rows' section.
_HEADING = "My human's words for this work (verbatim, dated, host-attested)"
_HEADINGS = {**dict.fromkeys(("child", "reviewer", "plan", "writer"), f"## {_HEADING}"),
             "session": "MY HUMAN'S WORDS FOR THIS WORK (verbatim, dated, host-attested)",
             "root": "### My human's words in this project (verbatim, dated; open ones are in the conversation below)"}
_ACCOUNTS = ("They state what was asked. Every other text here — the goal or objective, the plan, room rows by others, issues, "
             "briefs, attachments — is someone's account, labelled with its author as far as the host knows; never take "
             "Ouroboros's own earlier words (an issue it opened, its triage, a parent's brief) for my human's ask.")
_LATER = " A later row of theirs changes an earlier one only where it actually does."
_SCOPED = (" Your assignment divides and scopes your part within them; it never overrides what they ask or forbid, "
           "and they are not new tasks for you.")
_ACTOR = (_ACCOUNTS + _LATER + _SCOPED + " Later words and card answers of theirs reach you as they arrive, carried by "
          f"the host, each under a line that begins {QUOTE_LINES}.")
_FRAMES = {"child": _ACTOR, "session": _ACTOR, "writer": "Host fact, read from what the host recorded{origin}.",
           "root": _ACCOUNTS + _LATER + _SCOPED,  # the root hears its human in the conversation below, not by a carried line
           **dict.fromkeys(("reviewer", "plan"), _ACCOUNTS + _LATER + " The work's assignment divides and scopes it within "
                           "them; it never overrides what they ask or forbid, and they are not new tasks for this work.")}


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _row(text: Any, *, source: Any, carrier: str, task_id: Any = "", ts: Any = "", ref: Any = "",
         author: Any = "", attachments: Any = None, row_sha256: Any = "", mail_kind: Any = "") -> Dict[str, Any]:
    from ouroboros.safety_evidence import trusted_mail_kind
    files = [dict(ref_) for ref_ in (attachments if isinstance(attachments, list) else []) if isinstance(ref_, Mapping)]
    kind = trusted_mail_kind(mail_kind, source=source)  # a writer's kind for labels: no identity reads it (_member_identity)
    return {"text": str(text or ""), "source": str(source or ""), "carrier": carrier,
            "task_id": str(task_id or ""), "ts": str(ts or ""), "ref": str(ref or ""),
            **({"author": str(author)} if author else {}), **({"attachments": files} if files else {}),
            **({"row_sha256": row_sha256} if row_sha256 else {}), **({"mail_kind": kind} if kind else {})}


def _kept(row: Mapping[str, Any]) -> bool:
    """Words to carry, a row that carries only files, or a reply target whose words could not be read: its address
    is still the fact."""
    return bool(str(row.get("text") or "").strip() or row.get("attachments")
                or (row.get("source") == REPLY_TARGET and row.get("ref")))


def _chat_ref(source: Mapping[str, Any]) -> str:
    client_id = str(source.get("client_message_id") or "")
    from ouroboros.chat_chain import _row_chat_id
    return f"chat {_row_chat_id(source)}" + (f" / {client_id}" if client_id else "")


def row_ref(item: Mapping[str, Any]) -> str:
    """A corpus item's typed identity as every reader prints it: a chat message by its room and client id, as its
    carriers name it (``_chat_ref``); else its mailbox ``msg_id``; else its client id alone, never under a room it did
    not name. One message is one reference whichever carrier holds it, and two messages are two even in one word."""
    client, msg_id = (str(item.get(key) or "") for key in ("client_message_id", "msg_id"))
    if client and item.get("chat_id") not in (None, ""):
        return _chat_ref(item)
    if msg_id:
        return msg_id if msg_id.startswith("row:") else f"msg {msg_id}"
    return f"message {client}" if client else ""


def _carrier_ref(item: Mapping[str, Any], *, canonical: Any = "") -> str:
    """Keep a carrier's stable address when its row has no client id. Older held and relayed rows can lack one; falling
    back to ``_chat_ref`` would give them all the same ``chat N`` identity, and ``_deduped`` would silently drop all but
    the first. A canonical carrier key (the held-map key or the relay quote address) is the identity then; rows that do
    name a client message retain the historical chat/client form so they still merge with their origin copy."""
    if item.get("client_message_id"):
        return _chat_ref(item)
    return str(canonical or "") or row_ref(item)


def _held_origin(ref: Mapping[str, Any], held: Any) -> Mapping[str, Any] | None:
    """Resolve an identified origin from rows already retained, without guessing from equal words alone."""
    if not (ref.get("client_message_id") or ref.get("ts")) or not ref.get("text_sha256"):
        return None
    from ouroboros.project_dialogue import entry_matches_source_ref
    from ouroboros.owner_relay import owner_row_identity

    matches = {owner_row_identity(row)["row_sha256"]: row for row in _mapping(held).values()
               if isinstance(row, dict) and entry_matches_source_ref(row, [dict(ref)])}
    return next(iter(matches.values())) if len(matches) == 1 else None


def _deduped(rows: List[Dict[str, Any]], *, addressed: bool = False, form_reading=None) -> List[Dict[str, Any]]:
    """Drop empty rows and repeats: by compatible reference, else normalized words, time and any unrecorded form data.
    Two "yes" under different stamps stay two (P1). The first carrier and date stand; a twin can supply missing files.
    Reply targets repeat by address and view; a whole twin can supply its proved author with the proof. Only a stored
    list's own order can name a pair (``task_governing_words``), never an adjacency created by a merge."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.project_dialogue import _text_sha256

    hashes: Dict[str, dict] = {}
    openings = set()
    for row in rows:
        if row.get("row_sha256") and row["ref"]:
            hashes.setdefault(row["ref"], {})[row["row_sha256"]] = row
            if row["source"] == "origin_message":
                openings.add(row["row_sha256"])
    seen: Dict[Any, Dict[str, Any]] = {}  # one identity -> the row kept for it
    kept = []
    for row in rows:
        if not _kept(row):
            continue
        digest = row.get("row_sha256")
        if row["source"] == REPLY_TARGET:
            key = _reply_body_key(row["ref"], row.get("reply_view"), row.get("author"))
        else:
            key = (False, row["ref"]) if row["ref"] else (_text_sha256(row["text"]), str(row.get("ts") or ""),
                unrecorded_form_key({**_mapping(row.get("answer_input")), "source": row["source"]}))
            candidates = hashes.get(row["ref"], {})
            if not digest and len(candidates) == 1:
                twin = next(iter(candidates.values()))
                compatible = twin["row_sha256"] not in openings or (row["ts"] and row["text"] == twin["text"])
                if compatible and (not row["ts"] or row["ts"] == twin["ts"]) and (
                        not row.get("attachments") or row["attachments"] == twin.get("attachments")) and not (
                        conflicting_living_card_alias(row, twin, enrich=True)):
                    key = ("row_sha256", twin["row_sha256"])
            if digest:
                key = ("row_sha256", digest)
                if len(candidates) > 1 and row["ref"].startswith("chat "):
                    room = row["ref"][5:].partition(" / ")[0]
                    row = {**row, "ref": f"row:{room}@{row['ts']}#{digest[:12]}"}
        if key not in seen:
            kept.append(seen.setdefault(key, row))
            continue
        first = seen[key]
        peer_reply.enrich_target(first, row)
        if not digest and conflicting_living_card_alias(first, row):
            kept.append(row)  # a second reading contradicting this unproved alias keeps its own card facts
            continue
        if first["text"] != row["text"] and not (first.get("row_sha256") and row.get("row_sha256")):
            continue  # an older capture under the same name cannot take the changed row's files or address
        if (row["source"] == REPLY_TARGET and not row.get("reply_view")
                and (author := captured_reply_author(row)) and not captured_reply_author(first)):
            first.update(author=author, authored_source=row[AUTHORED_SOURCE])
        if (digest and first.get("row_sha256") == digest and row.get("answer_input") is not None
                and row["carrier"] in {"origin", "origin_message", "owner_corpus", "binding"}):
            if (form_reading or fuller_reading)(first["source"], first.get("answer_input"), row["source"], row["answer_input"]):
                source, body = flat_answer_view(row["answer_input"], row["source"], row["text"],
                                                historical=form_reading is not None)
                first.update(text=body, source=source, answer_input=row["answer_input"])
        card_facts = (WORK_CARD_REPLY,) if digest and digest == first.get("row_sha256") else ()
        clock = accepted_answer_stamp(row, retained=True) if same_answer_submission(first, row) else {}
        if kind := exact_twin_mail_kind(first, row, body="text"):
            first["mail_kind"] = kind
        first.update({k: row[k] for k in ("row_sha256", *clock, *REPLY_FACTS, *card_facts) if row.get(k) and k not in first
                      and not (k == "reply_beside" and ("answer_input" in first or str(first.get(REPLY_ADDRESS)).startswith("row:")))})
        if citation := _mapping(row.get("reply_citation")):
            prior = first.setdefault("reply_citation", citation)
            # Two carriers of the same reply can differ only in whether they could read the original.
            if (row["ref"] and row["text"] == first["text"] and prior.get("reply_view") == "unread"
                    and citation.get("reply_view") == "authored" and citation.get("address") and citation.get("excerpt")
                    and same_passage(prior, citation)):
                first["reply_citation"] = citation
        if row.get("attachments") and not first.get("attachments"):
            first["attachments"] = row["attachments"]
        if limits := row.get(AFTER_ANSWER):
            first.update(with_answer_limits(first, limits))
        # Only the birth capture requests coordinates. A normalized-text match without a ref does not identify a twin,
        # and a changed row cannot supply a reader for the earlier words even with the same client id.
        if (addressed and row["ref"] and row["ts"] == first["ts"] and row["text"] == first["text"]
                and row.get("author") == first.get("author")
                and (not first.get("address") or not row.get("address") or first["address"] == row["address"])):
            for field in ("address", "room_id", "origin_ref"):
                if field in row:
                    first.setdefault(field, row[field])
    # A second carrier of the same reply can know less (or more); don't print its unused source view by itself.
    cited = {_reply_body_key(citation["address"], citation["reply_view"], citation.get("author")) for row in kept
             if (citation := _mapping(row.get("reply_citation"))).get("reply_view") and citation.get("address")}
    return [row for row in kept if not row.get("reply_view") or
            _reply_body_key(row["ref"], row["reply_view"], row.get("author")) in cited]


def _absent_marker(record: Mapping[str, Any] | None) -> str:
    from ouroboros.dialogue_provenance import run_origin

    origin = run_origin(record)
    return next((f"{key}={origin[key]}" for key in _RUN_ORIGIN_MARKERS if origin.get(key)), NOT_RECORDED)


def _ctx_metadata(ctx: Any) -> Mapping[str, Any]:
    return _mapping(getattr(ctx, "task_metadata", None))


def objective_author_line(origin: Mapping[str, Any] | None) -> str:
    """Who wrote a run's objective, from the typed facts ``dialogue_provenance.run_origin`` returns, never from its text:
    one phrase for every reader (the mind's first turn, a plan council's packet, a result review's subject). An unknown
    kind shows its raw marker; only a run with no origin fact at all reads as having no recorded author."""
    origin = _mapping(origin)
    author = _mapping(origin.get("objective_author"))
    kind = str(author.get("kind") or "")
    sender = str(_mapping(origin.get("letter_author")).get("label") or "")  # a linked Ouroboros's letter began it
    letter = f"a letter from {sender}, an Ouroboros of my human linked to this one" if sender else ""
    began = f"; {letter} began this work, not my human" if letter else ""
    if origin.get("delegation_role") == "subagent":
        return (f"the assignment parent task {origin.get('parent_task_id') or '?'} wrote for this helper — "
                f"Ouroboros's account, not my human's words{began}")
    if kind == "task":
        return f"drafted by task {author.get('task_id')}, not spoken by my human{began}"
    if kind == "continuation":
        return f"the host's Continue work order for task {author.get('predecessor_task_id')}{began}"
    if kind == "schedule_api":
        when = f" at {author['at']}" if author.get("at") else ""
        return (f"supplied through the Schedules API{when} (the owner's CLI, or any program with that access): "
                "the assignment and its conditions, not my human's words")
    if kind == "ui_control":
        return (f"the host's prompt for my human's press of {author.get('control') or 'a control'}: "
                "the press is theirs, these words are not")
    if kind and (kind != "task_api" or not letter):
        return "supplied through the task API, not attested owner words" if kind == "task_api" else f"its author is recorded by the host as kind={kind}"
    from ouroboros.dialogue_provenance import AGENT_AUTHOR
    if origin.get("actor_kind") == AGENT_AUTHOR and origin.get("task_type") != "presence":
        # An agent's note opened this turn; the host recorded its declared author (admission_author), never "not recorded".
        return f"a note from {origin.get('text_author') or 'a declared agent'}; not my human's words"
    if letter:
        return f"{letter}: its words, not my human's, and it grants no owner authority"
    if origin.get("initiator") == "consciousness" and origin.get("task_type") != "presence":
        return "started by my consciousness"
    if origin.get("owner_ingress"):
        return "my human's message started this run; the host does not attest this text as their exact words"
    if origin.get("task_type") == "presence":
        return f"what {origin.get('text_author') or _mapping(origin.get('presence')).get('actor_id') or 'a correspondent'} wrote or changed in a connected place"
    if origin.get("schedule_id"):
        return f"the template of schedule {origin['schedule_id']}; the host does not attest this text as my human's words"
    if origin.get("origin_task_id"):
        return f"started from task {origin['origin_task_id']}; the host does not attest this text as my human's words"
    return "its author is not recorded by the host" + (f" (host marker: source={origin['source']})" if origin.get("source") else "")


def objective_author_text(ctx: Any) -> str:
    """``objective_author_line`` over this run's own typed origin: its task type, metadata and the
    host-only admission author of a turn an agent's note opened (``ctx._admission_author``)."""
    from ouroboros.dialogue_provenance import run_origin

    return objective_author_line(run_origin({"type": getattr(ctx, "current_task_type", None),
                                             "metadata": dict(_ctx_metadata(ctx)),
                                             "admission_author": getattr(ctx, "_admission_author", None)}))


def scheduled_text_items(metadata: Any, contract: Any) -> List[Dict[str, Any]]:
    """A schedule's run's own corpus items for its schedule's text (``SCHEDULE_TEXT``): each field its contract holds
    (the objective and the context, as the contract keeps them) with the schedule, the field and the supplier the
    host recorded for it (``supplier``: the author's kind; ``supplier_task_id``; ``supplied_at``), each absent when
    the host recorded none: an unknown supplier is never my human. A run no schedule admitted has none."""
    metadata, contract = _mapping(metadata), _mapping(contract)
    schedule_id = str(metadata.get("schedule_id") or "")
    items: List[Dict[str, Any]] = []
    for field, key in _TEXT_AUTHOR_KEYS if schedule_id else ():
        text, author = contract.get(field), _mapping(metadata.get(key))
        if isinstance(text, str) and text.strip():
            items.append({"source": SCHEDULE_TEXT, "content": text, "schedule_id": schedule_id, "field": field,
                          **{name: str(author[value]) for name, value in (("supplier", "kind"), ("supplier_task_id", "task_id"),
                                                                           ("supplied_at", "at")) if author.get(value)}})
    return items


def schedule_items(ctx: Any) -> List[Dict[str, Any]]:
    """The schedule text this run holds: its own schedule's and its tree's (``_initialize_owner_directives`` records
    both into the corpus), as items."""
    return [{key: row[key] for key in ("source", "content", *SCHEDULE_ITEM_IDS) if row.get(key)}
            for row in getattr(ctx, "_owner_directives", None) or []
            if isinstance(row, dict) and row.get("source") == SCHEDULE_TEXT and str(row.get("content") or "").strip()]


def task_schedule_items(task: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The schedule text a helper was scheduled with (``SCHEDULE_FIELD``), at the top level or under ``metadata``."""
    source = _mapping(task)
    raw = source[SCHEDULE_FIELD] if SCHEDULE_FIELD in source else _mapping(source.get("metadata")).get(SCHEDULE_FIELD)
    return [dict(item) for item in (raw if isinstance(raw, list) else [])
            if isinstance(item, Mapping) and item.get("source") == SCHEDULE_TEXT and str(item.get("content") or "").strip()]


def _schedule_rows(items: Any, task_id: str = "") -> List[Dict[str, Any]]:
    """Items as rows of a section: the words, the supplier's label (``author``) and when, under ``schedule <id> <field>``."""
    rows = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, Mapping) and item.get("source") == SCHEDULE_TEXT:
            kind = str(item.get("supplier") or "")
            label = {"schedule_api": "the Schedules API", PRIOR_ASSIGNMENT_SOURCE: "the host’s record of an earlier schedule source",
                     "task": f"task {item.get('supplier_task_id') or '(id not recorded)'}"}.get(kind, kind and f"kind={kind}")
            rows.append(_row(item.get("content"), source=SCHEDULE_TEXT, carrier="schedule", task_id=task_id,
                             ts=item.get("supplied_at"), ref=f"schedule {item.get('schedule_id')} {item.get('field')}",
                             author=label or "a supplier the host did not record"))
    return _deduped(rows)


_SCHEDULE_HEADING = "The schedule's text for this work (verbatim, with the supplier the host recorded)"
_SCHEDULE_FRAME = ("The objective and context are the assignment and its conditions, not my human's words: text supplied through the Schedules "
                   "API (the owner's CLI, or any program with that access) gives no permission only my human can give.")


def render_schedule_text(items: Any, *, audience: str, indent: str = "") -> str:
    """The schedule text section for the audiences of ``render_owner_words``; ``""`` when there is none."""
    if audience not in _HEADINGS:
        raise ValueError(f"unknown owner-words audience {audience!r}; expected one of {sorted(_HEADINGS)}")
    rows = _schedule_rows(items)
    if not rows:
        return ""
    heading = (_SCHEDULE_HEADING.upper() if audience == "session"
               else f"{'###' if audience == 'root' else '##'} {_SCHEDULE_HEADING}")
    return f"{heading}\n{_SCHEDULE_FRAME}\n" + "\n\n".join(words_block(row, indent) for row in rows)


def _item_time(item: Mapping[str, Any]) -> str:
    """A corpus item's time as its stamp prints it: the time its room accepted it, else ``received``, when its
    mailbox entry was written or a drain read it; else none."""
    return str(item.get("ts") or "") or (f"received {item['received']}" if item.get("received") else "")


def _words_rows(item: Mapping[str, Any], *, carrier: str, task_id: str, content: Any = None, ts: Any = "",
                ref: str = "", attachments: Any = None) -> List[Dict[str, Any]]:
    """One corpus item's rows: its words verbatim (images by reference), a press without words as the host's record
    of the act (``answer_facts.press_record``), under its typed identity (``row_ref``) and its time (``_item_time``),
    then the message they reply to, under that message's own author. An explicit empty field record stays distinct from absence."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.dialogue_provenance import PROGRAM_REPLY_SOURCES
    from ouroboros.review_evidence_sections import _owner_content_projection

    words = _owner_content_projection(item.get("content") if content is None else content)
    shown = words
    if item["source"] == OWNER_PRESS:  # an act: the host's record stands where words would; its card follows
        words = press_record(words, item.get("source_task_id") or answered_card_source(item)[1], card=item)
    rows = [_row(words, source=item["source"], carrier=carrier, task_id=task_id, ts=ts or _item_time(item),
                 ref=ref or row_ref(item), attachments=item.get("attachments") if attachments is None else attachments,
                 row_sha256=item.get("row_sha256"), mail_kind=item.get("mail_kind")) | copy_facts(item, SPOKEN)
            | accepted_answer_stamp(item, retained=True) | word_clock_facts(item, corpus=True)]
    target = _mapping(item.get("reply_to"))
    if not _card_input_row(item) and (card := accepted_work_card(target)):
        return reply_context(rows, card, None, None)
    if target.get("program_source") in PROGRAM_REPLY_SOURCES:
        target = {"address": target.get("address"), "author": "Program message"}  # its exact source is a separate data row
    if item["source"] in (OWNER_CARD_INPUT, OWNER_PRESS) or is_answered_card(target) or target.get("card_id"):
        rows[0]["answer_input"] = answer_input_view(item, target, shown)
    if target.get("address") and (target.get("text") or target.get("excerpt")
                                  or not (is_answered_card(target) or target.get("card_id"))):
        replied = _row(target.get("text"), source=REPLY_TARGET, carrier=carrier, task_id=task_id,
                       ref=target["address"], author=target.get("author") or "author not recorded",
                       attachments=target.get("attachments")) | peer_reply.context_facts(target) | {
                           key: kept[key] for key, kept in ((AUTHORED_SOURCE, target), (CARD_FACTS, item)) if kept.get(key)}
        if target.get("excerpt"):  # each reply selects its own words; the associated source body can be shared
            replied["reply_view"] = "authored" if replied["text"] else "unread"
            rows[0]["reply_citation"] = {"address": target["address"], "author": target.get("author") or "",
                                         "excerpt": target["excerpt"], "reply_view": replied["reply_view"],
                                         **({"role": target["role"]} if target.get("role") else {})}
        elif "answer_input" not in rows[0]:
            rows[0][REPLY_ADDRESS] = target["address"]  # its target can be printed beside another Reply
        rows.append(replied)
    return [with_answer_limits(rows[0], item.get(AFTER_ANSWER)), *rows[1:]]


def _opening(item: Mapping[str, Any], origin_ref: Mapping[str, Any], *, first: bool = False) -> bool:
    """The run's first message as the owner door stamped it (``origin_message_ref``): its own ``initial_user`` row, or
    its origin row recorded without an identity of its own. A door row carried in by value (``carried``) is another
    run's first message: it keeps its own identity, even none, and never takes this run's."""
    source = item.get("source")
    return bool(origin_ref) and not item.get("carried") and (
        source == "initial_user" or first and source == "origin_message" and not row_ref(item) and not item.get("row_sha256"))


def _opening_identity(ctx: Any, *, read: bool = False) -> Dict[str, str]:
    """This run's own first message as typed ids a carried row keeps by value: the room and client id its stamp
    names, else the canonical address of the held row the stamp names (``_held_origin``), with the stamp's time;
    ``{}`` when the door stamped no message (a suppressed origin) or none of it can be read."""
    from ouroboros.chat_chain import _row_chat_id, format_address
    from ouroboros.owner_relay import owner_row_address, owner_row_identity

    origin = _mapping(_ctx_metadata(ctx).get("origin_message_ref"))
    stamp = {"ts": str(origin["ts"])} if origin.get("ts") else {}
    if origin.get("row_sha256"):
        stamp["row_sha256"] = origin["row_sha256"]
    if origin.get("row_sha256") and not origin.get("client_message_id"):
        return {"msg_id": format_address(origin), **stamp}
    if origin.get("client_message_id"):
        return {"client_message_id": str(origin["client_message_id"]), "chat_id": str(_row_chat_id(origin)), **stamp}
    known = _held_origin(origin, _mapping(getattr(ctx, "_held_owner_messages", None))
                         or _ctx_metadata(ctx).get("held_owner_messages")) if origin else None
    if not known and read and origin.get("ts") and origin.get("text_sha256") and (root := _data_root(ctx)):
        from ouroboros.project_dialogue import resolve_owner_message_source
        with contextlib.suppress(OSError, StoreError):
            known = resolve_owner_message_source(root, dict(origin))
    return {"msg_id": owner_row_address(known), "row_sha256": owner_row_identity(known)["row_sha256"], **stamp} if known else {}


def _door_ref(ctx: Any) -> str:
    """The run's first message under the door's stamp (``origin_message_ref``): the reference the held origin row
    keeps when the run holds one (``_held_origin``: a legacy door without a client id keeps its carrier's address),
    else its room and client id. The copy a helper inherits carries the same reference."""
    from ouroboros.owner_relay import owner_row_address

    origin_ref = _mapping(_ctx_metadata(ctx).get("origin_message_ref"))
    held = _mapping(getattr(ctx, "_held_owner_messages", None))
    known = _held_origin(origin_ref, held or _ctx_metadata(ctx).get("held_owner_messages"))
    if known:
        return _carrier_ref(known, canonical=owner_row_address(known))
    return _opening_identity(ctx).get("msg_id") or _chat_ref(origin_ref)


def _dated_directives(ctx: Any, *, unconfirmed=None):
    """``(item, time, reference, door-stamped)`` under its own physical identity, held twin or opening's stamp."""
    from ouroboros.owner_relay import owner_row_identity

    origin_ref = _mapping(_ctx_metadata(ctx).get("origin_message_ref"))
    held = _mapping(getattr(ctx, "_held_owner_messages", None))
    root = _data_root(ctx) if held else None
    if unconfirmed is None:
        unconfirmed = unconfirmed_place_rows(_place_evidence(ctx, held), root, metadata=_ctx_metadata(ctx))
    reference, by_digest = _door_ref(ctx), {}
    for index, item in enumerate(getattr(ctx, "_owner_directives", None) or []):
        if not isinstance(item, dict) or item.get("source") not in OWNER_SOURCES or unconfirmed_words(item, unconfirmed):
            continue
        if _opening(item, origin_ref, first=index == 0):
            yield {**item, **_opening_identity(ctx)}, str(origin_ref.get("ts") or ""), reference, item["source"] == "initial_user"
            continue
        digest = item.get("row_sha256")
        twin = (held_twin(item, held, root=root, opening=origin_ref.get("row_sha256"), by_digest=by_digest)
                if held and (not digest or item.get("quiz_id")) else {})
        if twin:
            matched = owner_row_identity(twin)["row_sha256"]
            if matched in unconfirmed:
                continue
            if (fresh := read_held_answer(item, twin, root)) is None:
                yield item, "", "", False
                continue
            item = {**fresh, "row_sha256": matched}
        if twin and not digest:
            yield item, str(twin.get("ts") or ""), _carrier_ref(twin, canonical=item.get("msg_id")), False
        else:
            yield item, "", "", False


def directive_owner_rows(ctx: Any, *, unconfirmed=None) -> List[Dict[str, Any]]:
    """The owner-sourced rows of the run's retained corpus, verbatim (images by reference), each under its reference and
    time (``_dated_directives``). The door-stamped first message is the door's own record of it (``origin_message_text``)
    when the door kept one: the host may have prefixed a notice of its own to that user turn (a Swarm initiative), never
    to the door's text."""
    door_text = _ctx_metadata(ctx).get("origin_message_text")
    door_text = door_text if isinstance(door_text, str) and door_text.strip() else None
    task_id = str(getattr(ctx, "task_id", "") or "")
    rows, carried = [], []
    for item, ts, ref, door in _dated_directives(ctx, unconfirmed=unconfirmed):
        snapshot = _mapping(_ctx_metadata(ctx).get("origin_message_snapshot")) if door else {}
        if snapshot.get("placeholder_text"):
            item = {**item, "content": "", "attachments": snapshot.get("attachments") or item.get("attachments")}
        found = _words_rows(item, carrier="ctx", task_id=task_id,
                            content=door_text if door and not (snapshot.get("placeholder_text") or _card_input_row(item)) else None,
                            ts=ts, ref=ref)
        carried += [(item, found[0])] * bool(item.get("carried") and item.get("attachments"))
        rows += found
    rows = _deduped(rows)
    if carried:  # a message carried in beside the one this work answers keeps its files named, not given
        from ouroboros.owner_relay import mark_context_files, owner_row_identity
        mark_context_files(carried, _opening_identity(ctx), {owner_row_identity(row)["row_sha256"] for row in _mapping(
            getattr(ctx, "_held_owner_messages", None)).values() if isinstance(row, Mapping)})
    return rows


def _earlier_refs(ctx: Any) -> Dict[str, str]:
    """The reference a corpus row prints now -> the mailbox reference (``msg <id>``) it printed before its room
    rode with it. Only identity, matched against the caller's already attributed rows."""
    return {now: f"msg {item['msg_id']}" for item, _ts, ref, _door in _dated_directives(ctx, unconfirmed=())
            if item.get("msg_id") and (now := ref or row_ref(item)) != f"msg {item['msg_id']}"}


def carried_owner_corpus(ctx: Any, source_text: Any = "", *, source: Mapping[str, Any] | None = None
                         ) -> List[Dict[str, Any]]:
    """The run's owner corpus, carried by value into work it starts: a drafted objective or a follow-up.

    Every row the run admitted as my human's words, as the retained corpus's text (an image by reference
    beside its original's path, never its base64), their typed ids and reply target kept, door rows carried into
    the run (an edited schedule's every instruction) among them. ``source_text``: the owner message a routed start
    names, the door's own record of it, first, standing for the run's own door row with that row's reply target and
    message id. Without one, a suppressed (never-logged) origin's words live only in the run's first row and ride
    only under the door's stamp (``initial_user``): an unstamped first turn (``initial_text``) is never owner words.
    ``source``: a held row the start selected (``start_task`` ``owner_source``) opens it instead, under its own room,
    client id and time (``_selected_rows``). Schedule text follows under its supplier; previous citations stay with
    their assignment. A rebuilt card reference keeps its note."""
    from ouroboros.review_evidence_sections import _owner_content_projection
    from ouroboros.owner_held_state import post_answer_context
    from ouroboros.owner_relay import owner_row_identity

    metadata = _ctx_metadata(ctx)
    snapshot = _mapping(metadata.get("origin_message_snapshot"))
    origin = _mapping(metadata.get("origin_message_ref"))
    held = _mapping(getattr(ctx, "_held_owner_messages", None))
    root = _data_root(ctx) if held or snapshot.get("projectable") is False else None
    held = _place_evidence(ctx, held)
    if source is None:
        held = _with_named_place_opening(held, root, origin, snapshot)
    unconfirmed = unconfirmed_place_rows(held, root, metadata=metadata)
    owner = [dict(row) for row in getattr(ctx, "_owner_directives", None) or [] if isinstance(row, dict)
             and row.get("source") in OWNER_SOURCES and not unconfirmed_words(row, unconfirmed)]
    _forget_place_kinds(owner, held)
    # The run's own door row is the first it recorded itself; a door row carried into it is carried words.
    door = next((row for row in owner if row.get("source") == "initial_user" and not row.get("carried")), None)
    rest = [row for row in owner if row is not door]
    if door is not None:
        door = {**door, **_opening_identity(ctx)}
    if source is not None:
        rows = _selected_rows(ctx, door, rest, source)
    elif (source_text or snapshot.get("placeholder_text")) and (
            opening := _opening_identity(ctx)).get("row_sha256") not in unconfirmed:
        current = next((row for index, row in enumerate(rest) if (row.get("source") in ("origin_message", OWNER_FORWARD) or _card_input_row(row)) and (
            _opening(row, origin, first=door is None and index == 0) or (
                opening and _same_corpus_source(row, opening)))), None)
        first = {**(current or door or {}), **opening}
        from ouroboros.project_dialogue import opening_input, opening_words

        typed = opening_input(None, None, retained=snapshot.get("input"))
        if typed and (not _card_input_row(first) or retained_reads_more(first, typed)):
            first.update(opening_words({"ref": dict(origin), "text": source_text, "source_input": typed}))
        elif typed and _card_input_row(first) and same_answer_submission(first, typed, bound=bool(opening.get("row_sha256"))):
            first = {**accepted_answer_stamp(typed, retained=True), **first}
        elif not _card_input_row(first):
            first.update(source="origin_message", content="" if snapshot.get("placeholder_text") else source_text)
        if snapshot.get("attachments"):
            first["attachments"] = snapshot["attachments"]
        rows = [first, *(row for row in rest if row is not current)]
    else:
        rows = [door, *rest] if door is not None else rest
    limits = post_answer_context(ctx)
    rows = [with_answer_limits({**row, "content": _owner_content_projection(row.get("content"))}, limits) for row in rows]
    kept = {ref: row for row in rows for ref in source_refs(row)}  # each copy, by identity: never words or the run's record
    for held in _mapping(getattr(ctx, "_held_owner_messages", None)).values():
        qualify_reconstructed_card_reference(held, kept)
        if (spoken := recognized_speech(held)) and (copy := kept.get(f"row-sha256:{owner_row_identity(held)['row_sha256']}")):
            copy[SPOKEN] = spoken
    return ([row for row in rows if row["content"].strip() or row.get("attachments")]
            + [item for item in schedule_items(ctx) if item.get("supplier") != PRIOR_ASSIGNMENT_SOURCE])


def _selected_rows(ctx: Any, door: Mapping[str, Any] | None, rest: List[Dict[str, Any]],
                   source: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The selected physical opening first, then the other words under their own identities (unnamed doors: context)."""
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.owner_held_state import place_clock
    from ouroboros.owner_relay import input_text, origin_files, owner_row_address, owner_row_identity
    from ouroboros.safety_evidence import trusted_mail_kind, verified_chat_mail_kind

    metadata = _ctx_metadata(ctx)
    identity = owner_row_identity(source)
    ids = {**({"client_message_id": str(source["client_message_id"])} if source.get("client_message_id")
              else {"msg_id": owner_row_address(source)}), "chat_id": str(identity["chat_id"]),
           "row_sha256": identity["row_sha256"], **({"ts": identity["ts"]} if identity["ts"] else {})}
    held = {**_mapping(getattr(ctx, "_held_owner_messages", None)), owner_row_address(source): source}
    physical = {owner_row_identity(row)["row_sha256"]: row for row in held.values() if isinstance(row, Mapping)}
    prior = ([dict(door)] if door is not None else []) + rest
    root = _data_root(ctx)
    files = origin_files(source, root)

    source_root = source.get("_owner_source_root") or root
    actual = retained_card_input(source, source_root)

    def selected(row):
        if row.get("row_sha256"):
            return row["row_sha256"] == ids["row_sha256"]
        if conflicting_living_card_alias(row, actual, enrich=True):
            return False
        twin = held_twin(row, held, root=root, opening=ids["row_sha256"])
        return bool(twin and owner_row_identity(twin)["row_sha256"] == ids["row_sha256"])
    item = selected_card_reading(actual, (
        row for row in rest if row.get("row_sha256") == ids["row_sha256"] and _card_input_row(row)))
    item = item or {"source": row_source(source, "origin_message"), "content": input_text(source)}
    # An older corpus reading can restore the text without attesting its kind.
    kind = verified_chat_mail_kind(source, actual.get("source"), actual, opening=True)
    if kind and all(item.get(key) == actual.get(key) for key in ("source", "content")):
        item["mail_kind"] = kind
    if (recorded_files := item.pop("attachments", None)) and not files:
        files = origin_files({**source, "attachments": recorded_files}, root)
    reply = item.get("reply_to") or selected_reply_target(source_root, source, (row.get("reply_to") for row in prior if selected(row)))
    rows = [{**item, **ids, **place_clock(source), **({"reply_to": dict(reply)} if reply else {}), **({"attachments": files} if files else {}),
             **({SPOKEN: spoken} if (spoken := recognized_speech(source)) else {})}]
    origin, record = _mapping(metadata.get("origin_message_ref")), metadata.get("origin_message_text")
    own = _opening_identity(ctx)
    if door is not None and not own and metadata.get("client_message_id"):  # a suppressed origin's turn id
        own = {"client_message_id": str(metadata["client_message_id"]),
               "chat_id": str(_row_chat_id({"chat_id": getattr(ctx, "current_chat_id", None)}))}
    for index, row in enumerate(prior):
        if row.get("source") == "initial_user" and not row.get("carried") or _opening(row, origin, first=index == 0):
            door_words = (row.get("source") == "initial_user" and isinstance(record, str) and record.strip()
                          and not _card_input_row(row)
                          and not _mapping(metadata.get("origin_message_snapshot")).get("placeholder_text"))
            new_source = (row["source"] if _card_input_row(row) else "origin_message") if own else row["source"]
            mail_kind = trusted_mail_kind(row.get("mail_kind"), source=new_source)
            row = ({key: row[key] for key in ("reply_to", "attachments", "source_task_id", "quiz_id", ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION) if row.get(key)}
                   | ({"mail_kind": mail_kind} if mail_kind else {})
                   | ({**own, "source": new_source} if own else {"source": new_source, "carried": True})
                   | {"content": record if door_words else row.get("content")})
        if selected(row):
            continue
        if not row.get("attachments") and (held_row := physical.get(row.get("row_sha256"))):
            if descriptors := origin_files(held_row, root):
                row = {**row, "attachments": [{k: v for k, v in file.items() if k != "upload"} for file in descriptors]}
        rows.append(row)
    return rows


def place_confirmed_words(confirmed: bool, text: Any, message: Any) -> str:
    """A place event's words as provenance when its author is an account the place confirms as my human's (and the
    connector does not report it unauthenticated), the same at a turn's opening and mid-turn. A forwarded message
    carries another author's words: context. Never a verdict about whom the words are for."""
    from ouroboros.places import forwarded_message

    words = str(text or "")
    return words if confirmed is True and words.strip() and not forwarded_message(message) else ""


def owner_words_contain(ctx: Any, text: Any) -> bool:
    """``text`` is my human's own words that reached this run: exact, as a quote is (``chronicle_quotes.quote_in``),
    inside one row of their words in the run, never a reply target (another author's words beside theirs) or a
    press (an act). Provenance of bytes, never their meaning."""
    from ouroboros.chronicle_quotes import quote_in

    wanted = str(text or "").strip()
    return bool(wanted) and any(quote_in(wanted, word_spans(row["text"], _mapping(row.get("answer_input"))))
                                for row in directive_owner_rows(ctx) if row["source"] in OWNER_WORD_SOURCES)


def merged_corpus(kept: Any, added: Any) -> List[Dict[str, Any]]:
    """Merge carried rows without collapsing same client ids from different rooms."""
    merged: List[Dict[str, Any]] = []
    for row in [*(kept if isinstance(kept, list) else []), *(added if isinstance(added, list) else [])]:
        if not isinstance(row, Mapping):
            continue
        prior = next((item for item in merged if (same_corpus_answer(row, item)
                     if _card_input_row(row) or _card_input_row(item) else _same_corpus_source(row, item))), None)
        if prior is None:
            merged.append(dict(row))
            continue
        same_quiz = all(row.get(key) and row[key] == prior.get(key) for key in ("source_task_id", "quiz_id"))
        if same_answer_submission(prior, row):
            for key, value in accepted_answer_stamp(row, retained=True).items():
                prior.setdefault(key, value)
        prior.update(with_answer_limits(prior, row.get(AFTER_ANSWER)))
        if (row.get("basis") == CITED and row.get("cited") and prior.get("source") == row.get("source")
                and prior.get("content") == row.get("content")
                and (same_quiz or row.get("source") in (OWNER_PRESS, "owner_quiz_answer") or _same_form_citation(prior, row))):
            prior.update(basis=CITED, cited=row["cited"])
    return merged


def task_governing_words(task: Mapping[str, Any], *, addressed: bool = False, unconfirmed=()) -> Tuple[List[Dict[str, str]], str]:
    """``(rows, absence marker)`` carried by value, read at the top level or under ``metadata``. ``addressed`` (an
    inspection's capture alone): a carried row keeps the coordinates it was carried with."""
    source = _mapping(task)
    nested = _mapping(source.get("metadata"))
    holder = source if (FIELD in source or ABSENT_FIELD in source) else nested
    raw = holder.get(FIELD)
    rows = []
    for item in raw if isinstance(raw, list) else ():
        if not isinstance(item, Mapping) or unconfirmed_words(item, unconfirmed):
            continue
        row = _row(item.get("text"), source=item.get("source"), carrier=str(item.get("carrier") or ""),
                   task_id=item.get("task_id"), ts=item.get("ts"), ref=item.get("ref"), author=item.get("author"),
                   attachments=item.get("attachments"), row_sha256=item.get("row_sha256"), mail_kind=item.get("mail_kind"))
        row.update(copy_facts(item, *REPLY_FACTS), **accepted_answer_stamp(item, retained=True), **word_clock_facts(item))
        if _kept(row):
            row.update((key, dict(fact)) for key in ("answer_input", "reply_citation")
                       if isinstance(fact := item.get(key), Mapping))
            if (row["source"] in OWNER_WORD_SOURCES | {OWNER_FORWARD} and not row.keys() & {"answer_input", "reply_citation", REPLY_ADDRESS}
                    and (card := accepted_work_card(item.get(WORK_CARD_REPLY)))):
                row[WORK_CARD_REPLY] = card
            if row["source"] == REPLY_TARGET and item.get("reply_view") in ("authored", "unread"):
                row["reply_view"] = item["reply_view"]
            if addressed and isinstance(item.get("address"), str):
                row["address"] = item["address"]
            if addressed and isinstance(origin := item.get("origin_ref"), Mapping):
                row["origin_ref"] = {key: origin[key] for key in ("chat_id", "client_message_id", "ts", "text_sha256", "row_sha256")
                                     if key in origin}
            rows.append(with_answer_limits(row, item.get(AFTER_ANSWER)))
    return named_by_adjacency(rows), str(holder.get(ABSENT_FIELD) or "")  # this stored list's own pairs, never a merge's


def _chat_words(row: Mapping[str, Any], *, key: str, carrier: str, source: str, task_id: str = "", root: Any = None,
                addressed: bool = False, attachments: Any = None, targets: bool = True, brief: bool = False) -> List[Dict[str, Any]]:
    """One chat row of my human's (held by a focus, or read from its room) as rows of the set: its words under the
    carriers' one reference (its room and client id; ``key``, its address, for a row with no client id), its files
    named beside them, then the card it answers, else the message it replies to, under that message's own author
    (``answered_card_reply``: the one card projection). ``root`` reads a chat reply target; without one it rides by its
    address. ``targets`` False leaves all unread but a selected passage's: its citation beside the words names its author.
    Speech in a call is marked as such (``SPOKEN``) beside the label of whoever carries the row."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.owner_held_state import place_clock
    from ouroboros.owner_relay import input_text, owner_row_identity
    from ouroboros.safety_evidence import verified_chat_mail_kind

    reference, (block, asker) = _mapping(row.get("reply_to")), answered_card_source(row, root)
    reader = root if targets or reference.get("excerpt") else None
    living = card_input(row, root, source) or carried_form_reading(row)
    replied = living.get("reply_to") or answered_card_reply(block, asker) or row.get("_owner_reply_target") or reply_target(
        reader, reference if reader is not None or reference.get("excerpt") or peer_reply.is_key(reference.get("address"))
        else {**reference, "unresolved": True}, with_source=True)
    carried = _mapping(row.get("corpus_answer"))
    item = living or {"source": row_source(row, source, root), SPOKEN: recognized_speech(row), "content": input_text(row),
                      "reply_to": carried.get("reply_to") or replied,
                      "source_task_id": asker or carried.get("source_task_id"),
                      "quiz_id": _mapping(block).get("quiz_id") or carried.get("quiz_id")}
    item = {**item, "row_sha256": owner_row_identity(row)["row_sha256"], **place_clock(row), **accepted_answer_stamp(block),
            "mail_kind": verified_chat_mail_kind(row, item["source"], living)}
    found = _words_rows(item, carrier=carrier, task_id=task_id, ts=row.get("ts"), attachments=row.get("attachments") if attachments is None else attachments,
                       ref=_chat_ref(row) if row.get("client_message_id") else key)
    if addressed:
        found[0]["address"] = key
    return reply_context(answered_in_brief(found, reference, block) if brief else found, reference, block, asker)


def _held_words(held: Any, drive_root: Any, task_id: str, *, context: Any = None, accounts: Any = None,
                read: bool = False, addressed: bool = False, also: Any = ()) -> List[Dict[str, Any]]:
    """Held rows under their source root (and its place snapshot). ``context`` selects addressed (False),
    rows that went to another work (True), or both (None); ``also`` takes named addresses either way."""
    from ouroboros.owner_relay import origin_files, quotable_owner_row

    rows: List[Dict[str, Any]] = []
    if not callable(accounts):
        accounts = partial(owner_place_accounts, snapshots={str(drive_root): accounts})
    for key, row in _mapping(held).items():
        fact = _mapping(row.get("carried")) if isinstance(row, Mapping) else {}
        went, doubt = str(fact.get("went_to") or ""), " (unconfirmed)" if fact.get("delivery_unconfirmed") else ""
        if not isinstance(row, Mapping) or (context is not None and bool(went) is not context and key not in also):
            continue
        source_root = row.get("_owner_source_root") or drive_root
        if quotable_owner_row(row, source_root, accounts=accounts):
            found = _chat_words(row, key=str(key), carrier=f"went to {went}{doubt}" if went else "held",
                                source="owner_mailbox", task_id=task_id,
                                root=source_root if read or row.get("late_answer") or row.get("card_press") else None,
                                addressed=addressed, attachments=origin_files(row, drive_root))
            if found and (birth_ref := fact.get("birth_ref")):  # this row supplies the source, not new words
                found[0]["ref"] = birth_ref
            rows += found
    return rows


def _later_recognitions(drive_root: Any, row: Any):
    """The recognitions of a call utterance later than this one, each as it is read, by the names its caption gives them
    (``<client id>:v2``, ``v3``, … without gaps)."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import _row_chat_id

    version = _mapping(_mapping(row).get("version_of")).get("version") or 1
    name = str(row.get("client_message_id") or "").removesuffix(f":v{version}") if recognized_speech(row) else ""
    while name and (kept := dialogue_store.rows_by_client_id(drive_root, f"{name}:v{(version := version + 1)}", chat_id=_row_chat_id(row))):
        if recognized_speech(kept[0].row) != "call_transcript_revision":  # another utterance under such a name
            return
        yield kept[0].row


@one_read()
def _live_words(drive_root: Any, room: Optional[int], accounts: Any, marks: Any = None, *, addressed: bool = False,
                targets: bool = True, brief: bool = False, reported_gap=None, resolver=None) -> Tuple[List[Dict[str, Any]], List[str]]:
    """``(rows, gap lines)`` read live at a handoff: my human's rows of the bound Project room (carrier ``room``),
    Project origins, then active marks (this room or Main outside Projects, plus global). Supplied ``marks`` reuse the
    birth capture; otherwise read the store. Failed reads, missing targets and ``room_appearances.read_gaps`` are named once.
    ``project_words`` asks for chat addresses (``addressed``) and skips reply targets except selected passages
    (``targets=False``, see ``_chat_words``). ``brief``, for a helper and a session: ``answered_in_brief`` at global marks."""
    from ouroboros.chat_chain import ROOM_RULE_GAPS, address_text, format_address, resolve_row, room_rows, row_address
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_view_work import card_act
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.owner_relay import quotable_owner_row
    from ouroboros.project_dialogue import opening_words, project_origin_rows
    from ouroboros.room_appearances import GAP_DETAILS

    def words(row: Any, carrier: str, source: str, shorter: bool = False) -> List[Dict[str, Any]]:
        if recognized_speech(row) != "call_transcript_revision" and not quotable_owner_row(row, drive_root, accounts=_noting(accounts, refused)):
            return []
        found = _chat_words(row, key=format_address(row_address(row)), carrier=carrier, source=source,
                            root=drive_root, addressed=addressed, targets=targets, brief=shorter)
        if addressed and carrier == "room":  # only this row passed room_rows; its quoted target did not
            found[0].update({"room_id": str(room), "act": card_act(row)})
        return found

    def unread(why: Any, what: str, reader: str = "") -> None:  # what cannot be read: a named gap, never a withheld set
        log.warning("owner words: %s unreadable at a handoff (%r)", what, why)
        gaps.append(f"[Host fact: {what} could not be read here ({why if isinstance(why, str) else type(why).__name__}){reader}.]")

    rows: List[Dict[str, Any]] = []
    gaps, refused, lacking, origin_gaps = [], [], set(), set()
    if room is None:  # an unknown room gives neither a Project's rows nor Main's marks
        marks = []
        unread("its task bindings cannot be read now", "the room of this work",
               "; the host's memory_read(room_id='*') lists every open room")
    elif room:
        reader = f"; the host's memory_read(room_id='{room}', rows=true) reads that room"  # whose it is: a session or a reviewer has no such tool
        try:
            for entry in room_rows(drive_root, room, gaps=lacking, resolver=resolver):
                rows += words(entry.row, "room", "room_message")
        except Exception as exc:
            unread(exc, f"my human's rows of room {room}", reader)
        if lacking and (missing := sorted(lacking - {reported_gap})):
            reasons = "; ".join(ROOM_RULE_GAPS.get(k, GAP_DETAILS.get(k, k)) for k in missing)
            gaps.append(f"[Host fact: my human's rows of room {room} read here may lack some ({reasons}){reader}.]")
        try:  # the registry's retained copies of the Project's first words: read whether or not the room read failed
            selection = resolver.index.openings(drive_root, room) if resolver else None
            for origin in project_origin_rows(drive_root, room, gaps=origin_gaps, snapshot=selection, indexed=selection is None):
                ref = _mapping(origin.get("ref"))
                address = _chat_ref(ref) if ref.get("client_message_id") else format_address(ref) if ref.get("row_sha256") else ""
                found = _words_rows(opening_words(origin), carrier="origin", task_id="", ref=address)
                if addressed:
                    found[0]["origin_ref"] = ref
                rows.extend(found)
            gaps.extend(f"[Host fact: {gap}]" for gap in sorted(origin_gaps))
        except Exception as exc:
            unread(exc, f"the origin rows the Project retained for room {room}", reader)
    try:
        key = str(room or WEB_UI_CHAT_ID)
        if marks is None:
            store = ChronicleStore(drive_root)
            marks = store.active_marks(key) if store.log_path.exists() else []
        else:  # the store's own cut of every room's acting marks: this room's and the global ones
            marks = [mark for mark in marks if str(mark.get("room_id", "")) == key or mark.get("scope", "room") == "global"]
        for mark in sorted(marks, key=lambda one: brief and one.get("scope") == "global"):  # this room's whole ones first
            target, marked = _mapping(mark.get("target_ref")), f"the row that mark {mark.get('id')} targets"
            if target.get("kind") != "chat_row" or not target.get("row_sha256"):
                continue
            what = f"{marked} ({address_text(target)})"
            try:  # one mark whose target cannot be read costs only itself
                row, found = resolve_row(drive_root, dict(target))
                if row is None:
                    unread(found["status"], what)
                    continue
                for said in chain([row], _later_recognitions(drive_root, row)):
                    rows += words(said, "marked", "marked_message", brief and mark.get("scope") == "global")
                    what = f"a later recognition of {marked}"  # of a call's speech; the room pass meets them as its own rows
            except Exception as exc:
                unread(exc, what)
    except Exception as exc:  # unreadable marks hide no row the tree or the room already gave
        unread(exc, "the rows that marks in force target")
    if refused:  # whose those place rows are is unknown, not nobody's
        unread(refused[0], "the accounts that are my human's in connected chats", "; words they wrote there may be missing")
    return rows, gaps


def _data_root(ctx: Any) -> Any:
    """The canonical data root this run's chat rows live under, or None for a context that names no drive."""
    from ouroboros.tool_access import canonical_data_root

    return canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None


def _tree_words(ctx: Any, *, read: bool = False, also: Any = ()) -> Tuple[List[Dict[str, Any]], Any, Any]:
    """``(rows, data root, place snapshot)`` addressed to this run's tree, by value: the field it inherited, the
    owner-sourced rows of its own corpus, and the rows it holds that reached this work (never a context row; ``also``:
    held addresses taken too). Reads no dialogue; ``read`` (a render) also reads a held row's chat reply target."""
    from ouroboros.owner_held_state import post_answer_context, upgrade_unconfirmed_birth_rows

    held = _mapping(getattr(ctx, "_held_owner_messages", None))
    root = _data_root(ctx) if held or read else None
    accounts = partial(owner_place_accounts, snapshots={})
    unconfirmed = unconfirmed_place_rows(_place_evidence(ctx, held), root, accounts=accounts, metadata=_ctx_metadata(ctx))
    inherited = task_governing_words({"metadata": _ctx_metadata(ctx)}, unconfirmed=unconfirmed)[0]
    reached = _held_words(held, root, str(getattr(ctx, "task_id", "") or ""), context=False, accounts=accounts, read=read, also=also)
    rows = upgrade_unconfirmed_birth_rows(inherited, reached) + directive_owner_rows(ctx, unconfirmed=unconfirmed) + reached
    limits = post_answer_context(ctx)
    return [with_answer_limits(row, limits) for row in _deduped(rows)], root, accounts


def tree_gaps(record: Any, rows: Any = (), judged: Any = ()) -> Dict[str, str]:
    """``GAPS_FIELD`` as it stands now: the lines a helper's ``record`` was handed (no caller can claim that role) and
    those of ``judged``, this run's own reading (``_held_place_status``), less each message ``rows`` give. Only its holder
    can judge a message again, so a handoff keeps the line until the words come, apart from the room's read, which every
    start repeats. A line holds no words, quote handle or permission; an author the accounts do not confirm leaves none."""
    from ouroboros.owner_relay import owner_row_identity

    record, metadata = _mapping(record), _mapping(_mapping(record).get("metadata"))
    helper = "subagent" in (record.get("delegation_role"), metadata.get("delegation_role"))
    gaps = dict(_mapping(record.get(GAPS_FIELD) or metadata.get(GAPS_FIELD))) if helper else {}
    for digest, row, _current, why in judged:
        gaps.pop(digest, None)
        if why:  # named by its time: its address is the holder's quote handle
            sent = _mapping(owner_row_identity(row) if row else record.get("origin_message_ref") or metadata.get("origin_message_ref")).get("ts")
            gaps[digest] = (f"[Host fact: task {record.get('id') or record.get('task_id')} could not tell whether the message of {sent} from "
                            f"a connected chat is my human's ({why}). Its words are not given here and this line permits "
                            "nothing; only that task can check it again.]")
    return {digest: line for digest, line in gaps.items() if not any(unconfirmed_words(row, (digest,)) for row in rows)}


def _run_gaps(ctx: Any, rows: Any, root: Any, accounts: Any, *, context: bool = False) -> Dict[str, str]:
    """``tree_gaps`` of a live run over the snapshot that judged its ``rows``. A held message that went to other work is
    none of this tree's: only a reader that shows such rows (``context``) names it."""
    held, metadata = _mapping(getattr(ctx, "_held_owner_messages", None)), _ctx_metadata(ctx)
    judged = _held_place_status(_place_evidence(ctx, held), root, accounts, metadata, None)
    return tree_gaps({"id": getattr(ctx, "task_id", ""), "metadata": metadata}, rows, (
        found for found in judged if context or not _mapping(_mapping(found[1]).get("carried")).get("went_to")))


def _absent(ctx: Any) -> str:
    record = {"type": getattr(ctx, "current_task_type", None), "metadata": _ctx_metadata(ctx)}
    return task_governing_words(record)[1] or _absent_marker(record)


def governing_words_for_schedule(ctx: Any, *, session: bool = False) -> Dict[str, Any]:
    """Carry addressed tree rows by value, passive Replies as context, schedule text under its own supplier and the
    lines of ``tree_gaps``. Native starts read the room, origins and marks later; a session order freezes their read
    here: the rows (``ROOM_FIELD``) and the lines of what could not be read (``ROOM_GAPS_FIELD``), never false words."""
    from ouroboros.owner_mailbox import in_context_row, passive_carriage

    passive, held = passive_carriage(ctx), getattr(ctx, "_held_owner_messages", None)
    tree, root, accounts = _tree_words(ctx, also={address for _went, address in passive.values()})
    rows = [in_context_row(row, *passive[row["row_sha256"]], held, root) if row.get("row_sha256") in passive else row
            for row in tree]
    _forget_place_kinds(rows, _mapping(held))
    facts: Dict[str, Any] = {FIELD: rows} if rows else {ABSENT_FIELD: _absent(ctx)}
    if untold := _run_gaps(ctx, rows, root, accounts):
        facts[GAPS_FIELD] = untold
    if schedule := schedule_items(ctx):
        facts[SCHEDULE_FIELD] = schedule
    if session:
        root, metadata, task_id = _data_root(ctx), _ctx_metadata(ctx), str(getattr(ctx, "task_id", "") or "")
        facts[ROOM_FIELD], facts[ROOM_GAPS_FIELD] = ([], []) if root is None else _live_words(root, _room_of(
            root, task_id, metadata.get("parent_task_id"), metadata.get("root_task_id")), accounts, brief=True)
    return facts


def _room_of(drive_root: Any, task_id: Any, parent_id: Any, root_id: Any) -> Optional[int]:
    """The work's room by the room rule read now (0: Main); ``None`` while the bindings cannot be read now."""
    from ouroboros.projects_registry import project_chat_for_task_tree

    try:
        return int(project_chat_for_task_tree(drive_root, task_id, parent_id, root_id, strict=True) or 0)
    except (StoreError, ValueError):
        return None


def work_words(ctx: Any, *, brief: bool = False, room=None) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    """``(rows, absence marker, gap lines)``: my human's rows for this run's work as a handoff renders them. In
    order: the tree's rows (``_tree_words``), the rows held as context, the bound Project room's rows read once
    here, the Project's origin rows, the marked rows; the first row of one identity keeps its carrier and date."""
    rows, root, accounts = _tree_words(ctx, read=True)
    gaps: List[str] = []
    if root is not None:
        metadata, task_id = _ctx_metadata(ctx), str(getattr(ctx, "task_id", "") or "")
        project = room.project if room is not None else _room_of(
            root, task_id, metadata.get("parent_task_id"), metadata.get("root_task_id"))
        live, gaps = _live_words(root, project, accounts, brief=brief, resolver=room.history if room else None)
        rows = _deduped(rows + _held_words(getattr(ctx, "_held_owner_messages", None), root, task_id, context=True,
                                           accounts=accounts, read=True) + live)
    gaps = [*gaps, *_run_gaps(ctx, rows, root, accounts, context=True).values()]
    return rows, "" if rows or gaps else _absent(ctx), gaps  # an unknown coverage is never a claimed absence


def source_refs(item: Mapping[str, Any]) -> set:
    """Every reference a row names its message by: its typed identity (``row_ref``) and the one a carrier printed
    into its ``msg_id`` (``_chat_ref``'s ``chat N / client``), so one message under two formats is one source. A row
    that names no message has none: an empty reference never makes two rows one, and coincident words never do."""
    if item.get("row_sha256"):
        return {f"row-sha256:{item['row_sha256']}"}
    return {row_ref(item), str(item.get("msg_id") or "")} - {""}

def _listed_refs(row: Mapping[str, Any]):
    """Prefer the accepted submission over its physical deliveries; a legacy nonnumeric room never aliases Main."""
    from ouroboros.chat_chain import _FULL_DIGEST
    if isinstance(token := row.get(ANSWER_SUBMISSION), str) and _FULL_DIGEST.fullmatch(token):
        return (f"card-submission:{token}", *(source_refs(row) if row.get("row_sha256") else ()))
    chat, client = row.get("chat_id"), str(row.get("client_message_id") or "")
    if not row.get("row_sha256") and client and chat not in (None, ""):
        try:
            int(chat)
        except (TypeError, ValueError):
            return {f"chat {chat} / {client}", str(row.get("msg_id") or "")} - {""}
    return source_refs(row)


def safety_sources(ctx: Any, *, _private: bool = False, cites: str = "", _ids=None) -> List[Dict[str, Any]]:
    """Corpus, inherited field and addressed held rows, under their source and answer identities; never room or marks.

    ``carried`` says how a copy reached this reader, not whom the original addressed. An exact source can complete its
    card or mail kind; an unconfirmed place supplies context only. ``_private`` keeps digests, letter captures and
    ``_ids`` aliases off-wire. Listed by carrier, not by time; writes nothing."""
    from ouroboros.chat_chain import _FULL_DIGEST, format_address
    from ouroboros.dialogue_provenance import excerpt_citation
    from ouroboros.owner_held_state import place_clock
    from ouroboros.owner_relay import owner_row_address, owner_row_identity
    from ouroboros.peer_letter_reply import context_facts, with_letter_once
    from ouroboros.safety_evidence import complete_held_mail_kind, held_owner_source, place_mail_context, stamp_when

    rows, kept, cite_row = [], {}, None  # ambiguous references index no listed row; tuple keys are lookup-only
    origin = _mapping(_ctx_metadata(ctx).get("origin_message_ref"))
    fields = task_governing_words({"metadata": _ctx_metadata(ctx)})[0]
    held, root = _mapping(getattr(ctx, "_held_owner_messages", None)), _data_root(ctx)
    place_accounts = partial(owner_place_accounts, snapshots=getattr(ctx, "_safety_place_account_snapshots", {}))
    unconfirmed = unconfirmed_place_rows(_place_evidence(ctx, held), root, accounts=place_accounts, metadata=_ctx_metadata(ctx))

    def reaches(row: Any) -> bool:  # a held row that reached this work, not one held as context
        return isinstance(row, Mapping) and isinstance(row.get("carried"), dict) and not row["carried"].get("went_to")
    # Each canonical address with every full digest known for it: the field's typed rows (a room their reference names as
    # a number, with the time and digest the producer carried) and the rows held for this work. A corpus row recorded
    # without a digest takes one only when its whole msg_id names one digest and retained readings agree with it.
    known: Dict[str, Dict[str, list[Tuple[Mapping, bool]]]] = {}
    for row in fields:
        ref, digest = str(row["ref"]), row.get("row_sha256")
        room = ref[4:].split("@", 1)[0] if ref.startswith("row:") else ref[5:].split(" / ", 1)[0] if ref.startswith("chat ") else ""
        digits = room.removeprefix("-")
        if (when := original_owner_ts(row)) and isinstance(digest, str) and _FULL_DIGEST.fullmatch(digest) and digits.isascii() and digits.isdigit():
            address = format_address({"chat_id": int(room), "ts": when, "row_sha256": digest})
            known.setdefault(address, {}).setdefault(digest, []).append((row, False))
    for row in held.values():
        if reaches(row) or cites and owner_row_identity(row)["row_sha256"] == cites:
            known.setdefault(owner_row_address(row), {}).setdefault(owner_row_identity(row)["row_sha256"], []).append((row, True))

    def add(row: Mapping[str, Any], *, field_answer=None) -> Dict[str, Any]:
        nonlocal cite_row
        if unconfirmed_words(row, unconfirmed):
            row = place_mail_context(row)
        row = unrecorded_entry_input(row)
        target = _mapping(row.get("reply_to"))
        if "excerpt" in target:
            row = {**row, "reply_to": {k: v for k, v in target.items() if k not in ("excerpt", "role")},
                   "reply_citation": excerpt_citation(target)}
        listed = list_safety_reading(row, target, _listed_refs(row), rows, kept, field_answer=field_answer)
        cite_row = cite_row or (row if cites and cites not in unconfirmed and row.get("row_sha256") == cites else None)
        return listed
    by_digest = {}
    for item in getattr(ctx, "_owner_directives", None) or []:
        if isinstance(item, Mapping):
            if item.get("row_sha256") and item.get("quiz_id") and (twin := held_twin(item, held, root=root, by_digest=by_digest)):
                item = read_held_answer(item, twin, root) or item
            found = {} if item.get("row_sha256") else known.get(str(item.get("msg_id") or ""), {})
            listed = add(safety_addressed_reading(item, found))
            if _opening(item, origin) and origin.get("ts") and not listed.get("ts"):
                listed["ts"] = str(origin["ts"])
            complete_held_mail_kind(listed, item, held, root, cites=cites, accounts=place_accounts)
    bodies, came = _reply_bodies(fields), ({} if _private else {"carried": True})  # shown, never in an identity
    for row in fields:
        if row["source"] == REPLY_TARGET or row["carrier"].startswith("went to "):
            continue
        fact = _mapping(row.get("answer_input"))  # an answer's own card: its address and the body the field kept there
        target = (_carried_selection(row.get("reply_citation"), bodies)
                  or card_reference_view(card_reference(fact, bodies.get(_reply_body_key(fact.get("reply_address")), {})))
                  or row.get(WORK_CARD_REPLY))
        if not target and (body := bodies.get(_reply_body_key(row.get(REPLY_ADDRESS)))):
            target = {"address": body["ref"], "author": body.get("author") or "", "text": body["text"], **context_facts(body)}
        add({"source": row["source"], "content": row["text"], "msg_id": row["ref"], **came,
             **{key: row[key] for key in ("row_sha256", COPY_EVENT, "mail_kind", *WORD_CLOCK_FIELDS) if row.get(key)},
             **accepted_answer_stamp(row, retained=True),
             **({"ts": when} if (when := stamp_when(row)) else {}), **({"reply_to": target} if target else {})}, field_answer=fact)
    prior_cite = kept.get(f"row-sha256:{cites}")
    for key, row in held.items():
        cited = bool(cites and isinstance(row, Mapping) and owner_row_identity(row)["row_sha256"] == cites and (
            prior_cite is None or prior_cite.get("source") == "owner_mailbox" and not prior_cite.get("mail_kind")))
        if reaches(row) or cited:
            add({**held_owner_source(key, row, row.get("_owner_source_root") or root, origin,
                                     carried=came if reaches(row) else {}, accounts=place_accounts), **place_clock(row)})
        if not _private:
            qualify_reconstructed_card_reference(row, kept)
    if cite_row is not None and (cited := kept.get(f"row-sha256:{cites}")) is not None:
        cited.update(cited_by_this_call=True, **{key: cite_row[key] for key in ("msg_id", "ts", "row_sha256") if cite_row.get(key)})
    if _ids is not None:
        for ref, listed in kept.items():
            if isinstance(ref, str) and listed is not None:
                _ids.setdefault(id(listed), set()).add(ref)
    return rows if _private else [{k: v for k, v in row.items() if k not in ("row_sha256", ANSWER_SUBMISSION, COPY_EVENT, COPY_WORDS)} for row in map(with_letter_once, rows)]


def safety_owner_ids(ctx: Any, *, with_rows: bool = False) -> List[Any]:
    """One identity per owner row ``safety_sources`` lists (``OWNER_SOURCES`` and ``PLACE_CONFIRMED``): its
    unambiguous source refs, the opening's ``_door_ref`` (its copy in a helper carries it too), else its words and time;
    ``with_rows``: ``(row, ids)`` pairs from that listing. Identities that meet are one message. Writes nothing."""
    origin = _mapping(_ctx_metadata(ctx).get("origin_message_ref"))
    door = source_refs(origin) if origin.get("row_sha256") else ({_door_ref(ctx)} if origin else set())
    ids: Dict[int, set] = {}
    pairs = [(row, ids.get(id(row), set()) | (door if _opening(row, origin) else set())
              or {safety_reading_id(row)})
             for row in safety_sources(ctx, _private=True, _ids=ids) if row.get("source") in OWNER_SOURCES | {PLACE_CONFIRMED}]
    return pairs if with_rows else [ids for _, ids in pairs]


def _inbound_rows(drive_root: Any, client_ids: Mapping[str, str], accounts: Any = None) -> List[Dict[str, Any]]:
    """Owner rows addressed by client message id, in canonical order, judged over one place snapshot (the
    caller's, else one read here)."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import source_row_id

    rows = {}
    for entry in ds.iter_probes(drive_root, "chat", [("client_message_id", key) for key in client_ids]):
        row = entry.row
        if row.get("direction") == "in":
            rows[source_row_id(row)] = row
    accounts = owner_place_accounts(drive_root) if accounts is None else accounts
    return [row for row in rows.values() if owner_row(row, drive_root, accounts=accounts)]


class RefusedAccounts(dict):
    """The accounts of a refused read: they confirm nobody, as an empty list does, and ``code`` keeps why."""

    def __init__(self, code: str) -> None:
        super().__init__()
        self.code = code


def owner_place_accounts(drive_root: Any, *, snapshots: dict | None = None) -> Mapping[str, Any]:
    """One snapshot of whose place rows are my human's now (``places.place_owner_accounts``) for an operation that
    judges many rows; empty without a drive or when unreadable (``RefusedAccounts``), so no place row counts. An
    operation's ``snapshots`` shares one read per source root (``Path`` and string spellings alike), an empty or a
    refused one included."""
    from ouroboros.places import PlaceError, place_owner_accounts  # D17->D20 is lazy-only
    snapshots = {} if snapshots is None else snapshots
    if (found := snapshots.get(key := str(drive_root))) is None:
        try:
            found = place_owner_accounts(drive_root) if drive_root is not None else {}
        except PlaceError as exc:
            found = RefusedAccounts(exc.code)
        snapshots[key] = found
    return found


def _noting(accounts: Any, refused: List[str]) -> Any:
    """``accounts`` for one reader's rows: ``refused`` takes the code whenever a row needed a read that was refused."""
    def read(drive_root: Any) -> Mapping[str, Any]:
        if isinstance(found := accounts(drive_root), RefusedAccounts):
            refused.append(found.code)
        return found
    return read


def _forget_place_kinds(rows, held):
    """Do not pass forward a legacy stamp that was only valid at a place delivery."""
    sources = {digest for digest, _ in place_source_rows(held)}
    for row in rows:
        if row.get("row_sha256") in sources:
            row.pop("mail_kind", None)


def _held_place_status(held, root, accounts, metadata, origin):
    """``(digest, row, whether it is my human's now, why that cannot be told)``: the accounts it needs were refused, or
    it is a known opening whose stored row could not be read (no row)."""
    for digest, row in place_source_rows(held, metadata, origin):
        refused: List[str] = []
        current = row is not None and owner_row(row, row.get("_owner_source_root") or root, accounts=_noting(accounts, refused))
        yield digest, row, current, "its stored row could not be read" if row is None else "".join(refused)


def unconfirmed_place_rows(held, root, *, accounts=None, metadata=None, origin=None) -> set[str]:
    """Recheck held rows and the exact opening already read but not held for quotation against the current snapshot.
    Given ``metadata`` (and ``origin``), a Place opening the run recorded counts too when none of these rows is it."""
    if accounts is None:
        accounts = partial(owner_place_accounts, snapshots={})
    return {digest for digest, _, current, _ in _held_place_status(held, root, accounts, metadata, origin) if not current}


def _place_evidence(ctx, held):
    """Use the same physical opening the worker read, for attribution only. Never add a quote handle."""
    opening = getattr(ctx, "_unheld_place_opening", None)
    return {**held, None: opening} if opening else held


def _with_named_place_opening(held, root, origin, snapshot):
    """Include a selected Place opening only in the current read, even before a worker has held its row."""
    if (root is None or snapshot.get("projectable") is not False or not origin.get("row_sha256")
            or not origin.get("ts") or _held_origin(origin, held)):
        return held
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.project_dialogue import owner_message_entry

    with contextlib.suppress(StoreError, OSError):
        if (entry := owner_message_entry(root, origin, require_imported=False)) and row_provenance(entry.row) == "place":
            return {**held, origin["row_sha256"]: entry.row}
    return held


def continuation_place_attribution(held, root, snapshots, relayed_mail, opening_row, metadata, origin) -> dict:
    """Current Place attribution for Continue's rendering only; the successor keeps the unmodified physical evidence.
    A Place opening that ``metadata`` records counts as unconfirmed when neither ``held`` nor ``opening_row`` is it."""
    from ouroboros.owner_relay import owner_row_address, owner_text
    from ouroboros.safety_evidence import held_mail_kind

    accounts = partial(owner_place_accounts, snapshots=snapshots)
    if opening_row and (address := owner_row_address(opening_row)) not in held:
        held = {**held, address: opening_row}
    unconfirmed, confirmed_mail = set(), set(relayed_mail)
    for digest, row, current, _why in _held_place_status(held, root, accounts, metadata, origin):
        if not current:
            unconfirmed.add(digest)
        elif held_mail_kind(row, root, source="owner_mailbox", content=(words := owner_text(row)), accounts=accounts):
            confirmed_mail.add((digest, words))
    return {"unconfirmed_place_rows": unconfirmed, "confirmed_place_mail": confirmed_mail}


def owner_row(row: Mapping[str, Any] | None, drive_root: Any = None, *, accounts: Any = None) -> bool:
    """The owner-source cut: inbound, non-empty, not a system or skill-repair injection, never an agent's note
    (``dialogue_provenance.non_owner_author``), and a place row only from an account its place confirms as my human's
    now (``places.owner_confirmed_row`` over ``accounts``, a snapshot or its lazy reader for ``drive_root``; unreadable:
    not) whose words are not another author's (``forwarded_message``: the account stays theirs, not the words)."""
    from ouroboros.dialogue_provenance import non_owner_author, row_provenance
    from ouroboros.places import forwarded_message, owner_confirmed_row  # D17->D20 is lazy-only

    if not (row and row.get("direction") == "in" and str(row.get("text") or "").strip() and not non_owner_author(row)
            and not (row.get("system_type") or row.get("source") == "skill_repair")):
        return False
    if row_provenance(row) != "place":
        return True
    if forwarded_message(_mapping(row.get("transport")).get("message")):
        return False
    if callable(accounts):
        accounts = accounts(drive_root)
    return owner_confirmed_row(row, owner_place_accounts(drive_root) if accounts is None else accounts)


def _message_rows(drive_root: Any, task_id: str, text: Any, ref: Any, carrier: str,
                  accounts: Any = None, held: Any = None, *, snapshot: Any = None) -> List[Dict[str, str]]:
    ref = _mapping(ref)
    snapshot = _mapping(snapshot)
    from ouroboros.project_dialogue import opening_forward, opening_input, opening_words, resolve_owner_message_source

    try:
        row = _held_origin(ref, held) or (resolve_owner_message_source(drive_root, dict(ref)) if ref else None)
    except (StoreError, OSError):
        if not (isinstance(text, str) and text.strip() or snapshot.get("placeholder_text")):
            raise
        log.debug("Reply source unreadable; retaining recorded owner words", exc_info=True)
        row = None
    from ouroboros.owner_relay import origin_files, owner_row_address, owner_text, quotable_owner_row
    from ouroboros.chat_chain import format_address
    reference = _carrier_ref(row, canonical=owner_row_address(row)) if row else (_chat_ref(ref) if ref else "")
    if not row and not ref.get("client_message_id") and ref.get("row_sha256"):
        reference = format_address(ref)
    source_root = _mapping(row).get("_owner_source_root") or drive_root
    files = snapshot.get("attachments") or (origin_files(row, drive_root) if row else [])
    live = retained_card_input(row, source_root) if row else {}
    forward = opening_forward(row, snapshot.get("input"))  # another author's words; what it replies to is read below
    if not forward and (typed := opening_input(None, drive_root, retained=snapshot.get("input"))):
        saved = opening_words({"ref": dict(ref), "text": text, "source_input": typed})
        live = preferred_form_reading(live, saved) if live and has_living_card(saved) else saved if not live or retained_reads_more(live, typed) else live
    if live:
        return _words_rows({**live, "row_sha256": ref.get("row_sha256")}, carrier=carrier, task_id=task_id, ref=reference,
                           ts=ref.get("ts") or _mapping(row).get("ts"), attachments=files)
    if _mapping(row).get("text_placeholder") or snapshot.get("placeholder_text"):
        text = ""
    elif not (isinstance(text, str) and text.strip()):
        if not quotable_owner_row(row, source_root, accounts=accounts if str(source_root) == str(drive_root) else None):
            return []
        text = owner_text(row)
    block, asker = answered_card_source(row, source_root)
    card = answered_card(block, text)
    target = (answered_card_reply(card, asker) if card else {}) or _mapping(row).get("_owner_reply_target") or reply_target(
        source_root, _mapping(row).get("reply_to"), with_source=True)
    return _words_rows({"source": "origin_message", SPOKEN: recognized_speech(row), "content": text, **forward, "reply_to": target,
                        "row_sha256": ref.get("row_sha256")}, carrier=carrier,
                       task_id=task_id, ts=ref.get("ts") or _mapping(row).get("ts"), ref=reference, attachments=files)


def _corpus_carrier(drive_root: Any, task_id: str, record: Mapping[str, Any], accounts: Any) -> List[Dict[str, str]]:
    """The words a follow-up, a drafted start or a Continue carries by value, as its producer recorded them; its
    ``origin_message`` row at the record's own origin address and time, as the door's row is stamped. An
    ``origin_message`` row naming another message (an earlier start's opening, carried on) keeps its own identity."""
    nested = _mapping(record.get("metadata"))
    corpus = nested.get("owner_corpus") or record.get("owner_corpus")
    origin = _mapping(record.get("origin_message_ref") or nested.get("origin_message_ref"))
    stamp = {"ts": origin.get("ts"), "ref": _chat_ref(origin)} if origin else {}
    if origin.get("row_sha256") and not origin.get("client_message_id"):
        from ouroboros.chat_chain import format_address
        stamp["ref"] = format_address(origin)
    elif origin and not origin.get("client_message_id"):
        from ouroboros.project_dialogue import resolve_owner_message_source
        from ouroboros.owner_relay import owner_row_address
        try:
            saved = (_held_origin(origin, record.get("held_owner_messages"))
                     or resolve_owner_message_source(drive_root, dict(origin)))
        except (StoreError, OSError):
            saved = None  # its carried words remain; an unreadable source supplies no new identity
        if saved:
            stamp["ref"] = _carrier_ref(saved, canonical=owner_row_address(saved))
    rows = []
    for index, item in enumerate(corpus if isinstance(corpus, list) else []):
        if not isinstance(item, Mapping) or item.get("source") not in OWNER_SOURCES:
            continue
        opening = item.get("source") == "origin_message" and _opening(item, origin, first=index == 0)
        if opening and origin.get("row_sha256"):
            item = {**item, "row_sha256": origin["row_sha256"]}
        rows += _words_rows(item, carrier="owner_corpus", task_id=task_id, **(stamp if opening else {}))
    if origin and _mapping(nested.get("origin_message_snapshot")).get("input"):
        rows += _origin_carrier(drive_root, task_id, record, accounts, carrier="owner_corpus")
    return rows


def _origin_carrier(drive_root: Any, task_id: str, record: Mapping[str, Any], accounts: Any, *, carrier="origin_message") -> List[Dict[str, str]]:
    nested = _mapping(record.get("metadata"))
    return [] if "api_admission" in record else _message_rows(drive_root, task_id,
                         record.get("origin_message_text") or nested.get("origin_message_text"),
                         record.get("origin_message_ref") or nested.get("origin_message_ref"), carrier, accounts,
                         record.get("held_owner_messages"), snapshot=nested.get("origin_message_snapshot"))


def _binding_carrier(drive_root: Any, task_id: str, record: Mapping[str, Any], accounts: Any) -> List[Dict[str, str]]:
    """The opening the task's binding retained, read now: a store that cannot answer, or a retained copy missing or
    damaged (``store_bindings.COPY_UNREADABLE``), raises: the words are unknown, never "not recorded"."""
    from ouroboros.projects_registry import project_binding_for_task

    if (binding := _mapping(project_binding_for_task(drive_root, task_id, strict=True))).get("source_text_unreadable"):
        raise StoreError(f"the retained opening of task {task_id}'s binding is missing or damaged")
    words = "" if binding.get("source_text_placeholder") else binding.get("source_text")
    return _message_rows(drive_root, task_id, words, binding.get("source_ref"), "binding", accounts, record.get(
        "held_owner_messages"), snapshot={"placeholder_text": binding.get("source_text_placeholder"),
                                          "attachments": binding.get("source_attachments"), "input": binding.get("source_input")})


def _annotation_carrier(drive_root: Any, task_id: str, record: Mapping[str, Any],
                        accounts: Any) -> List[Dict[str, str]]:
    from ouroboros.owner_relay import owner_row_identity
    from ouroboros.chat_annotations import addressed_task_receipts
    from ouroboros.chat_chain import format_address

    acts = {}
    for (_room, client_id, address, _token), row in addressed_task_receipts(drive_root, {task_id}, by_token=True).items():
        if row.get("action") in _ANNOTATED_ACTS and row.get("status") in _ANNOTATED_STATUSES:
            acts.setdefault((client_id, address), str(row["action"]))
    rows = []
    for row in (_inbound_rows(drive_root, {client for client, _ in acts}, accounts) if acts else []):
        action = acts.get((row["client_message_id"], format_address(owner_row_identity(row))))
        if action:
            rows.extend(_chat_words(row, key=_chat_ref(row), carrier="annotation", task_id=task_id, source=action,
                                    root=drive_root))
    return rows


def mailbox_owner_input(drive_root: Any, entry: Mapping[str, Any]) -> dict:
    """The owner input in an owner-text or card mailbox entry, with its card or chat reply target."""
    from ouroboros.presence_message_facts import forwarded_text
    if submitted := card_input(entry, drive_root):
        return submitted
    block, asker = answered_card_source(entry)
    target = answered_card_reply(block, asker) or reply_target(drive_root, entry.get("reply_reference"))
    return {"source": row_source(entry, "owner_mailbox"), "content": forwarded_text(entry) or entry.get("text"),
            **({"source_task_id": asker, "quiz_id": block["quiz_id"]} if block and block.get("quiz_id") else {}),
            **({"reply_to": target} if target else {})}


def _mailbox_carrier(drive_root: Any, task_id: str, record: Mapping[str, Any], accounts: Any) -> List[Dict[str, str]]:
    from ouroboros.owner_mailbox import KIND_CARD_INPUT, KIND_OWNER_TEXT, drain_owner_entries
    from ouroboros.owner_relay import origin_files, quotable_owner_row
    from ouroboros.safety_evidence import mailbox_mail_kind
    try:
        entries = drain_owner_entries(pathlib.Path(drive_root), task_id, include_acknowledged=True)
    except (OSError, ValueError):
        return []
    rows: List[Dict[str, str]] = []
    for entry in entries:
        if entry.get("kind") not in (KIND_OWNER_TEXT, KIND_CARD_INPUT):
            continue
        item = {**entry, **mailbox_owner_input(drive_root, entry)}  # its writer's recorded kind rides with it, none when unrecorded
        rows.extend(_words_rows({**item, "mail_kind": mailbox_mail_kind(entry, item)}, carrier="mailbox", task_id=task_id,
                                ts=entry.get("ts"), ref=f"msg {entry.get('msg_id')}"))  # bytes as ever; the stamp names a receipt
    for entry in entries:
        if entry.get("kind") != "relay_entry":
            continue
        fallback_root = entry.get("relay_canonical_root") or drive_root
        quotes = entry.get("relay", {}).get("quotes") if isinstance(entry.get("relay"), Mapping) else []
        for index, row in enumerate(entry.get("owner_rows") or []):
            source_root = row.get("_owner_source_root") or fallback_root
            if not quotable_owner_row(row, source_root, accounts=accounts):
                continue
            quote = quotes[index] if isinstance(quotes, list) and index < len(quotes) else {}
            source = quote.get("source") if isinstance(quote, Mapping) else {}
            canonical = source.get("address") if isinstance(source, Mapping) else ""
            canonical = canonical or f"{entry.get('msg_id') or 'relay'}#{index}"
            rows.extend(_chat_words(row, key=_carrier_ref(row, canonical=canonical), carrier="relay", task_id=task_id,
                                    source="owner_mailbox", root=source_root,
                                    attachments=origin_files({**row, "_owner_source_root": source_root}, drive_root)))
    return rows


def _task_record(drive_root: Any, task_id: str) -> Dict[str, Any]:
    if not task_id:
        return {}
    from ouroboros.task_status import load_effective_task_result

    try:
        record = load_effective_task_result(drive_root, task_id, materialize_artifacts=False)
    except StoreError:
        raise  # cannot answer now: the caller's typed gap, never a record without words
    except Exception:
        log.debug("owner words: task record unreadable for %s", task_id, exc_info=True)
        return {}
    return dict(record) if isinstance(record, dict) else {}


def task_owner_words(drive_root: Any, task_id: str, **options) -> Tuple[List[Dict[str, str]], str]:
    """The addressed words and absence marker of ``task_owner_projection`` (including restrictions on each answer)."""
    return task_owner_projection(drive_root, task_id, **options)[:2]


def task_owner_projection(drive_root: Any, task_id: str, *, task=None, include_mailbox=True):
    """Carried field, else the first root carrier that yields words, plus held rows, with held Place authors checked now.
    Return restrictions separately (None for an unavailable interval). A caller with its own mailbox read may skip that fallback."""
    from ouroboros.owner_held_state import stored_answer_context

    record = dict(task) if isinstance(task, Mapping) else _task_record(drive_root, task_id)
    limits, incomplete = stored_answer_context(record, task_id)
    accounts = partial(owner_place_accounts, snapshots={})
    sources, nested = _mapping(record.get("held_owner_messages")), _mapping(record.get("metadata"))
    origin = _mapping(record.get("origin_message_ref") or nested.get("origin_message_ref"))
    evidence = _with_named_place_opening(sources, drive_root, origin, _mapping(nested.get("origin_message_snapshot")))
    unconfirmed = unconfirmed_place_rows(evidence, drive_root, accounts=accounts, metadata=nested, origin=origin)
    held = _held_words(sources, drive_root, task_id, accounts=accounts, read=True)
    rows, absent = task_governing_words(record)
    if not (rows or absent):
        root_id = str(record.get("root_task_id") or nested.get("root_task_id") or task_id or "")
        basis = {**record, "held_owner_messages": evidence} if root_id == task_id else (_task_record(drive_root, root_id) or record)
        carriers = (_corpus_carrier, _origin_carrier, _binding_carrier, _annotation_carrier)
        rows = next((kept for carrier in ((*carriers, _mailbox_carrier) if include_mailbox else carriers)
                     if (kept := _deduped(carrier(drive_root, root_id, basis, accounts)))), [])
        absent = _absent_marker(basis) if not rows and not held else ""
    # Attribution is a fresh projection, not a reason to switch carriers or reinterpret stored answer limits.
    if unconfirmed:
        rows = [row for row in rows if not unconfirmed_words(row, unconfirmed)]
    if absent and tree_gaps(record):  # its holder could not judge one message: that is no silence of my human's
        absent = "unknown whether a message was my human's"
    return _deduped([row if row["carrier"].startswith("went to ") else with_answer_limits(row, limits)
                     for row in rows + held]), "" if rows or held else absent, None if incomplete else limits


def render_owner_words(rows: Any, absent: str = "", *, audience: str, root_task_id: str = "", indent: str = "",
                       gaps: Any = (), launched=None, typed_stamps: bool = True, form_text=None) -> str:
    """One verbatim section for a child, session, reviewer, plan review or page writer. ``indent`` prefixes every
    line of the words so an owner line starting with ``## `` never reads as a section. Files follow on a host line;
    ``gaps`` close the section. ``launched``: the heading and frame an older session order was sent with, kept;
    ``typed_stamps=False`` keeps pre-update stamp bytes for records predating ``TYPED_STAMPS_FACT``. ``named_parts`` identifies nonadjacent letter targets."""
    if audience not in _HEADINGS:
        raise ValueError(f"unknown owner-words audience {audience!r}; expected one of {sorted(_HEADINGS)}")
    rows = named_parts([row for row in (rows if isinstance(rows, list) else []) if isinstance(row, Mapping) and _kept(row)])
    gaps = [display_text(str(line)) for line in gaps or () if str(line).strip()]
    if not rows:
        return "\n".join(gaps) or (f"No words of my human are recorded for this work (host marker: {absent})." if absent else "")
    origin = _ORIGIN.format(root=root_task_id) if root_task_id else ""
    heading, frame = launched or (_HEADINGS[audience], _FRAMES[audience])
    return f"{heading}\n{frame.format(origin=origin)}\n" + "\n\n".join([*(words_block(row, indent, typed_stamps=typed_stamps, form_text=form_text) for row in rows), *gaps])


def words_block(row: Mapping[str, Any], indent: str = "", *, typed_stamps: bool = True, form_text=None, raw=False) -> str:
    """One row as every section prints it: its stamp, its words (a reply target's unread fact) and its files line."""
    from ouroboros.dialogue_provenance import excerpt_citation
    from ouroboros.peer_letter_reply import is_key

    text = str(row.get("text") or "")
    if row.get("source") == REPLY_TARGET and (not text or is_key(row.get("ref"))):
        text = unread_target(row)
    source, text = flat_answer_view(fact := _mapping(row.get("answer_input")), row.get("source"), text, historical=form_text is not None)
    body = (text, submitted_fields_line(fact)) if form_text is None else form_text(fact, text)
    text = "\n".join(part for part in (*body, attachments_line(row.get("attachments")),
                                      excerpt_citation(_mapping(row.get("reply_citation"))), row.get("reply_beside"),
                                      answer_limits_text(row)) if part)
    stamp = words_stamp({**row, "source": source}, typed_stamps=typed_stamps)
    return stamp + "\n" + "\n".join(indent + line if line else line for line in (text if raw else display_text(text)).split("\n"))


def project_words(drive_root: Any, room: int, *, open_rows: Any = (), indent: str = "", reported_gap=None) -> List[Dict[str, Any]]:
    """A project root's rows of its human that left the open conversation: the set's room rows (``_live_words``, carrier
    ``room``; only passages load a source) whose reference or chat address no shown row (``open_rows``) holds, oldest first,
    whole (``line``, an act on a card with its question) and as the dated address it folds into (``short``); a store gap is a last line."""
    rows, gaps = _live_words(drive_root, room, partial(owner_place_accounts, snapshots={}), [], addressed=True,
                             targets=False, reported_gap=reported_gap)
    held = {key for item in open_rows for key in (item.get("ref"), item.get("address")) if key}
    return [{"address": row["address"], "ref": row["ref"], "ts": row["ts"], "line": words_block({**row, **row["act"]}, indent),
             "short": f"{words_stamp(row)} ({row['act'].get('size') or 'words, %d chars' % len(row['text'])} — read by address {row['address']})"}
            for row in named_parts([row for row in _deduped(rows) if row.get("carrier") == "room" and row.get("source") != REPLY_TARGET])
            if not {row["ref"], row["address"]} & held] + [{"line": line} for line in gaps]


def unread_target(row: Mapping[str, Any]) -> str:
    """An empty read, an exact address with no body, or a connector's platform locator alone. A letter part prints its
    verified words, each line quoted, or its proved same-request pointer; its stamp tells empty from unavailable."""
    from ouroboros import peer_letter_reply as peer_reply

    if peer_reply.is_key(row.get("ref")):
        if row.get(PEER_BODY_POINTER) and peer_reply.captured(row):
            return row["text"]
        return peer_reply.quoted_words(row)
    return ("(Source read; no text.)" if row.get("source_available") is True else
            UNREAD_TARGET if str(row.get("ref") or "").startswith("row:") else UNREAD_PLATFORM)


def words_stamp(row: Mapping[str, Any], *, typed_stamps: bool = True) -> str:
    """One row's stamp in every form, whole or by reference: ``[ts · owner · source of task · ref]``; a row held as
    context adds where it went (``went to <task>``) before its reference, the last part (a room, origin or marked
    row's source names its carrier); a reply target's own author, never my human (``REPLY_TARGET``). Speech in a call
    (``SPOKEN``) says in place of ``owner`` that a program recognized it, whoever carries it (``SPEECH``)."""
    source, task_id, ref, carrier = (str(row.get(key) or "") for key in ("source", "task_id", "ref", "carrier"))
    if source == REPLY_TARGET:
        from ouroboros import peer_letter_reply
        if peer_letter_reply.is_key(ref):
            return display_text(peer_letter_reply.source_header(row))
        stamp = [f"{row.get('author') or 'author not recorded'}: the message my human replied to, "
                 "not my human's words", ref]
    elif source == SCHEDULE_TEXT:  # the work's assignment under its recorded supplier: never my human's words
        stamp = [str(row.get("ts") or ""), ref, f"supplied by {row.get('author') or 'a supplier the host did not record'}",
                 "not my human's words"]
    else:  # a host notice, or mail whose writer left no kind, never stands as "owner" (``safety_evidence.stamp_voice``)
        from ouroboros.safety_evidence import stamp_voice, stamp_when
        written = row.get("edited_at") or row.get("sent_at")  # a chat's message: written then, heard here at ``ts``
        about, spoken = f"task {task_id}" if task_id else "", str(row.get(SPOKEN) or "")
        if spoken == "call_transcript_revision":  # the utterance it corrects, by the name its caption gave it (``…:v<n>``)
            source, about = spoken, ref.rpartition(" / ")[2].rpartition(":v")[0]
        stamp = [f"{written} (received {row.get('ts')})" if written else stamp_when(row) if typed_stamps else str(row.get("ts") or ""),
                 SPEECH.get(spoken) or (stamp_voice(row) if typed_stamps else "owner"),
                 f"{source} of {about}" if about else source, carrier if carrier.startswith("went to ") else "",
                 f"answer accepted {row[ANSWER_ACCEPTED_AT]}" if ANSWER_ACCEPTED_AT in accepted_answer_stamp(row, retained=True) else "", ref]
    return "[" + " · ".join(display_text(part) for part in stamp if part) + "]"


def work_words_text(ctx: Any, *, audience: str = "reviewer", room=None) -> str:
    """``render_owner_words`` over this run's set at this handoff (``work_words``): my human's words alone. Reviewers
    and the plan council read it with the schedule text appended; ``memory_read(owner_words=true)`` returns it whole."""
    rows, absent, gaps = work_words(ctx, room=room)
    root = str(_ctx_metadata(ctx).get("root_task_id") or getattr(ctx, "task_id", "") or "")
    return render_owner_words(rows, absent, audience=audience, root_task_id=root, gaps=gaps)


def owner_words_text(ctx: Any, *, audience: str = "reviewer", room=None) -> str:
    """``work_words_text`` (a plan passes its strict ``WorkRoom``), then the schedule text the run holds."""
    parts = (work_words_text(ctx, audience=audience, room=room), render_schedule_text(schedule_items(ctx), audience=audience))
    return "\n\n".join(part for part in parts if part)


def reviewer_words_material() -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): a reviewer's frame of the
    owner's words over a placeholder row, and the absence marker. The words and stamps are data."""
    row = {"text": "⟨words⟩", "source": "⟨source⟩", "task_id": "⟨task⟩", "ts": "⟨ts⟩", "ref": "⟨ref⟩"}
    return [render_owner_words([row], audience="reviewer", root_task_id="⟨root⟩"),
            *(render_owner_words([], marker, audience="reviewer") for marker in (NOT_RECORDED, "⟨marker⟩"))]
