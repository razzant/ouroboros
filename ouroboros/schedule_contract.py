"""Shared validation helpers for queue-backed schedules."""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import math
import re
from collections.abc import Mapping
from typing import Any
from zoneinfo import ZoneInfo


_SCHEDULE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
SCOPED_EXCERPT_REFS = "schedule_excerpt_refs"  # host-only identities in a frozen admission or same-room Continue
SCHEDULE_PLACE = "schedule_place"  # beside them: the recipient that admission was made for; a moved Continue keeps it
CARRIED_PLACE_CAPTURE_SHA = "carried_place_capture_sha256"  # host promotion only, a sibling of presence
LIVE_PLACE_CAPTURE_PREFIX = "live:"  # the existing unprefixed proof is scheduled history
LOCAL_QUIZ_FIELDS = frozenset({"late_answer", "_update_quiz_opening_seq", "_update_quiz_post_answer", "_update_quiz_mirrors"})
RESERVED_TEMPLATE_FIELDS = frozenset({
    "lead",  # the room's primary is captured by the host when the occurrence is admitted
    "processing",  # and so is its processing tier, beside it
    "started_recipient",  # host-stamped start confirmation for a remote recipient
    "room_choice",  # the model one start was allowed to name for the room it registers
    "work_kind", "owner_ingress", "schedule_writer_kind", "wake_cause", "focus", "consciousness_cause", "origin_wake_task_id",
    "focus_transport",
    "workspace_root", "workspace_mode", "memory_mode", "drive_root",
    "child_drive_root", "budget_drive_root", "parent_task_id",
    "root_task_id", "delegation_role", "task_constraint",
    "task_id", "session_id", "actor_id", "headless_child_drive_root",
    # Owner Surface Fact: a scheduled task is machine-fired — no owner message
    # stands behind it, so a template must never smuggle a sending-surface
    # descriptor (incl. a forged received_at) into owner_client. Admission
    # rejects the key loudly; _task_from_schedule filters it from records
    # persisted before this rule.
    "client_surface",
    # The owner door's stamp (``run_origin.owner_ingress``) is minted by owner
    # routing for one accepted turn; a machine-fired template never carries it,
    # nor ``start_task``'s recorded absence of one.
    "origin_message_ref", "origin_message_text", "origin_message_snapshot",
    "origin_suppressed", "origin_message_absent",
    "admission_author", "declared_author",
    "billing_group", "continuation", "followup_relation", "followup_origin",
    "followup_hold", "followup_released", "followup_wait",
    "continuation_of", "origin_task_id", "origin_root_task_id",
    # The occurrence identity is minted by the scheduler for one admission (#1315).
    "schedule_occurrence", "last_outcome", "previous_run_open",
    # The words a tree carries (``owner_words.FIELD``/``SCHEDULE_FIELD``) and a control press
    # (``ui_control``) are minted for a helper or a pressed run, never by a template.
    "governing_owner_words", "governing_owner_words_absent", "governing_schedule_text", "ui_control", SCOPED_EXCERPT_REFS,
    SCHEDULE_PLACE, CARRIED_PLACE_CAPTURE_SHA,
    # A linked Ouroboros's letter and its agent author (``peer_letters.CARRIED``) are stamped by the letter
    # door alone. A schedule that letter's work wrote keeps them in its host writer's origin
    # (``stamp_schedule_writer``), which the fired task takes them from; a template never carries them.
    "peer_letter", "letter_author",
}) | LOCAL_QUIZ_FIELDS
# Host facts a template legitimately holds, which only the schedule writers set
# (``schedule_lifecycle``, ``tools.followup``): who supplied each text field and the
# words of the run that scheduled or edited it. The owner's Schedules door ignores a
# caller's copy (a GET's included) and names it in its answer, rather than refusing.
HOST_ATTESTED_TEMPLATE_FIELDS = frozenset({"objective_author", "context_author", "owner_corpus"})

# A Presence carrier (``dialogue_provenance``: a speaker's metadata and the binding work acts for). Only the host's
# follow-up writer copies one by value onto a Place follow-up it writes (``tools.followup``). The Schedules door sets a
# caller's copy aside and keeps a stored host follow-up's own; a fired run drops it from every other row, old ones too.
PLACE_CARRIER_FIELDS = ("presence", "presence_binding_authority", "presence_binding_relation")
# The scheduler freezes this proof in the occurrence. The digest binds the captured event and its notes,
# not the assignment or current thread tail. Older promotions copied all of `presence`, never its sibling proof.
PLACE_CAPTURE_SHA = "place_capture_sha256"
# A negative provenance fact rides inside the Place carrier when a new root inherits the route but not the occurrence.
UNVERIFIED_PLACE_CAPTURE = "unverified_scheduled_capture"


def place_capture_sha(presence):
    if not isinstance(presence, dict) or not presence:
        return ""
    capture = {key: presence[key] for key in ("binding_id", "event", "observed_text", "staged_attachments",
                                              "place_id", "place", "circle", "transport_skill") if key in presence}
    return hashlib.sha256(json.dumps(capture, sort_keys=True).encode("ascii")).hexdigest()


def scheduled_run(metadata):
    """This run descends from a schedule, even if a rebind carries only its historical event proof."""
    if not isinstance(metadata, Mapping):
        return False
    presence = metadata.get("presence")
    return bool(metadata.get("schedule_id") or metadata.get("schedule_occurrence") or "schedule_writer_kind" in metadata
                or (CARRIED_PLACE_CAPTURE_SHA in metadata and not carried_live_capture(metadata))
                or (isinstance(presence, Mapping) and PLACE_CAPTURE_SHA in presence))


def carried_live_capture(metadata):
    """The kind of a carried proof; readers still verify its digest before using the capture."""
    proof = metadata.get(CARRIED_PLACE_CAPTURE_SHA)
    return isinstance(proof, str) and proof.startswith(LIVE_PLACE_CAPTURE_PREFIX)


def original_place_capture(metadata):
    """The native producer's event identity, only after excluding schedule, API and rebind carriers."""
    identity = metadata.get("presence_event_identity")
    return isinstance(identity, str) and bool(identity)


def api_place_claim(metadata):
    """The Tasks door never attested a Place event, even in versions accepting arbitrary presence metadata."""
    author, surface = metadata.get("objective_author"), metadata.get("client_surface")
    if isinstance(author, Mapping) and author.get("kind") == "task_api":
        return True
    # The old Tasks door overwrote client_surface with just a caller-chosen channel. A promotion could
    # keep it or (for mine=True) omit it when replacing objective_author. Its absence is not a witness.
    return isinstance(surface, Mapping) and surface.keys() == {"channel"} and isinstance(surface["channel"], str)


def retained_place_capture_source(metadata):
    """A carrier whose evidence must come from a frozen witness, never from a supplied event identity."""
    return CARRIED_PLACE_CAPTURE_SHA in metadata or scheduled_run(metadata) or api_place_claim(metadata)


def witnessed_place_capture_sha(metadata):
    """Check the frozen proof, or the exact digest handed on by a prior verified rebind. Never re-attest the bytes."""
    presence = metadata.get("presence")
    if not isinstance(presence, dict) or presence.get(UNVERIFIED_PLACE_CAPTURE) is True or api_place_claim(metadata):
        return ""
    occurrence = metadata.get("schedule_occurrence")
    if metadata.get("schedule_id") or "schedule_occurrence" in metadata:
        # A scheduled run must prove its own frozen occurrence; a legacy template could supply metadata.
        sha = occurrence.get(PLACE_CAPTURE_SHA) if isinstance(occurrence, Mapping) else None
    elif carried_live_capture(metadata):
        if scheduled_run(metadata):
            return ""  # a scheduled run cannot borrow a native Place rebind's proof
        sha = metadata[CARRIED_PLACE_CAPTURE_SHA].removeprefix(LIVE_PLACE_CAPTURE_PREFIX)
    else:
        sha = metadata.get(CARRIED_PLACE_CAPTURE_SHA)
    return sha if sha and sha == place_capture_sha(presence) else ""


def inherited_place_capture_sha(metadata):
    """A genuine captured event or a proved scheduled copy can be handed to a new follow-up; no retroactive proof."""
    if not isinstance(metadata, Mapping):
        return ""
    presence = metadata.get("presence")
    if not isinstance(presence, dict) or presence.get(UNVERIFIED_PLACE_CAPTURE) is True:
        return ""
    if retained_place_capture_source(metadata):
        return witnessed_place_capture_sha(metadata)
    return place_capture_sha(presence) if original_place_capture(metadata) else ""


def task_followup_row(record):
    """Whether the host's follow-up writer wrote ``record``: its source, and an origin kept outside the template.
    The Schedules door writes every other row (``source`` ``owner``); a template supplies neither."""
    if not isinstance(record, dict) or record.get("source") != "task_followup":
        return False
    origin = record.get("followup_origin")
    lineage = (record.get("task") or {}).get("metadata") or {}
    return bool((isinstance(origin, dict) and origin.get("task_id"))
                or (isinstance(lineage, dict) and lineage.get("origin_task_id")))


def without_place_carrier(record, metadata):
    """A template's metadata without its Presence carrier, unless the host wrote ``record`` as a task's follow-up."""
    if task_followup_row(record):
        return metadata
    return {key: value for key, value in metadata.items() if key not in PLACE_CARRIER_FIELDS}


def local_quiz_opening_metadata(metadata):
    """An occurrence can carry answers in its corpus, but never owns a local quiz-answer opening."""
    if metadata.get("schedule_id") and LOCAL_QUIZ_FIELDS.intersection(metadata):  # already-admitted legacy rows
        return {key: value for key, value in metadata.items() if key not in LOCAL_QUIZ_FIELDS}
    return metadata


# Schedule-only facts: installation that read the original, and recipient of its exact addressed Reply.
ADDRESSED_REPLY = "addressed_reply"
SOURCE_INSTALL = "source_install_id"
SHARED_SOURCE = "shared_source_index"
PREVIOUS_OBJECTIVE = "previous_objective"  # archive-only span when the original schedule had no explicit citation
# Beside the installation, the recipient (``[chat, project]``) of a source carried from another definition: the one its
# run was admitted for, ``None`` where nothing proved it (then no recipient reads it). A new definition, its replacement
# and its own recipient never change it.
SOURCE_RECIPIENT = "source_recipient"
CORPUS_TEXT = "owner_corpus_text"  # which text a definition's stored words were written with (``keep_corpus_text``)
# A note writer's recorded audience (``[chat, project]``), not the room where the scheduler shows the note.
NOTE_DESTINATION = "note_destination"
# Beside ``ts``, a confirmed place message's provider identity and capture time (``owner_continue.PLACE_ROW_FACTS``).
PLACE_FACTS = ("conversation_id", "message_id", "received")


def without_schedule_facts(row):
    return {key: value for key, value in row.items()
            if key not in (ADDRESSED_REPLY, SOURCE_INSTALL, SOURCE_RECIPIENT, SHARED_SOURCE, PREVIOUS_OBJECTIVE)}


def schedule_recipient(binding, *, drive_root=None):
    """An already recorded chat and its Project room binding, not the folder a Main task uses."""
    room, project = str(binding.get("chat_id") or ""), binding.get("project_id") or ""
    if not (room.isascii() and room.removeprefix("-").isdecimal() and room.removeprefix("-").lstrip("0")
            and isinstance(project, str)):
        return None
    if drive_root is not None and room != "1" and not project:
        from ouroboros.project_admission import ProjectAdmissionError, reserved_project_for_chat
        from ouroboros.store import StoreError

        try:  # an incomplete Project binding is not proof of a non-Project recipient
            if reserved_project_for_chat(drive_root, int(room)):
                return None
        except (ProjectAdmissionError, StoreError, ValueError, OSError):
            return None
    return [room, "" if room == "1" else project]


def assignment_destination(record):
    if record.get("kind") in {"notify", "note"}:  # an older note's unrecorded room is not inferred now
        place = record.get(NOTE_DESTINATION)
        return (schedule_recipient(dict(zip(("chat_id", "project_id"), place)))
                if isinstance(place, list) and len(place) == 2 else None)
    return schedule_recipient(record.get("task") or {})


def assignment_text_key(record):
    """The present text of a definition as one value: a note's line, or a task's objective and context."""
    note = record.get("kind") in {"notify", "note"}
    source = record.get("notification" if note else "task") or {}
    text = [source.get("text"), "" if note else source.get("context") or ""]
    return hashlib.sha256(json.dumps(text).encode("ascii")).hexdigest()


def keep_corpus_text(record, uncited=None):
    """Where a writer stores words with a definition's text, record which text that was, and how many of its messages, in
    archive order, an objective written without a citation may have come from: by default every one it stores now."""
    if corpus := ((record.get("task") or {}).get("metadata") or {}).get("owner_corpus"):
        record[CORPUS_TEXT] = {"sha256": assignment_text_key(record), "uncited": len(corpus) if uncited is None else uncited}
    else:
        record.pop(CORPUS_TEXT, None)


def words_came_with_text(record):
    """Only the writer's matching text record binds the stored words to the current assignment.

    Earlier editors could change the text or carry additional words without restamping its supplier.
    Their unbound words stay earlier sources in their own audience, even if the schedule never changed.
    """
    kept = record.get(CORPUS_TEXT)
    return isinstance(kept, dict) and kept.get("sha256") == assignment_text_key(record)


def uncited_sources(record):
    """That number (``keep_corpus_text``), or all of them where no writer recorded it with the present text. A message
    after them is a separate instruction: a citation or the Schedules door gave every objective written since."""
    kept = record.get(CORPUS_TEXT)
    return kept.get("uncited", float("inf")) if isinstance(kept, dict) and words_came_with_text(record) else float("inf")


def assignment_history_refs(row, mark, destination, install):
    """Original audience and local source are both required; a recipient recorded on the source itself comes first."""
    place = row[SOURCE_RECIPIENT] if SOURCE_RECIPIENT in row else mark.get("destination")
    if not (destination and isinstance(place, list) and len(place) == 2 and install
            and row.get(SOURCE_INSTALL) == install and not row.get("relay_source_root")
            and schedule_recipient({"chat_id": place[0], "project_id": place[1]}) == destination):
        return {}
    if SOURCE_RECIPIENT in row:
        return dict.fromkeys(sorted(scoped_excerpt_refs(row)), destination[0])
    if row.get("source") == "schedule_text":  # another definition's text: the one now holding it is not its audience
        return {}
    refs = assignment_source_refs(row)
    same_room = (addressed_reply_place(row, refs) == destination if ADDRESSED_REPLY in row
                 else destination[0] in refs.values())
    return refs if same_room else {}


def assignment_history_addresses(record, corpus, destination, install):
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE

    prior = record.get("prior_owner_corpus") or []
    addresses = {}
    for mark in corpus:
        if isinstance(mark, dict) and mark.get("source") == PRIOR_ASSIGNMENT_SOURCE:
            index = mark.get("prior_index")
            if type(index) is int and 0 <= index < len(prior) and isinstance(prior[index], dict):
                addresses[index] = (assignment_history_refs(prior[index], mark, destination, install),
                                    mark.get("condition") is True)
    return addresses


def assignment_source_in_scope(row, addresses, destination, install):
    """Whether a stored source belongs in this recipient's view: the recipient recorded on it, and its full original's."""
    if SOURCE_RECIPIENT in row and not assignment_history_refs(row, {}, destination, install):
        return False
    if SHARED_SOURCE not in row:
        return True
    anchor = row[SHARED_SOURCE]
    return type(anchor) is int and anchor in addresses and bool(addresses[anchor][0])


def assignment_snapshot_key(row):
    """Exact value equality of a saved JSON row, except for its installation/Reply witness."""
    return assignment_value_key(row.get(SHARED_SOURCE)), assignment_value_key(without_schedule_facts(row))


def assignment_value_key(value):
    if isinstance(value, dict):
        return frozenset((key, assignment_value_key(item)) for key, item in value.items())
    if isinstance(value, list):
        return tuple(map(assignment_value_key, value))
    return value


def with_schedule_answer(row, twin):
    """An identified companion of the same quiz can fill its clock and limits without changing audience."""
    from ouroboros.answer_facts import AFTER_ANSWER, accepted_answer_stamp, with_answer_limits

    if all(row.get(key) and row[key] == twin.get(key) for key in ("source_task_id", "quiz_id")):
        return with_answer_limits({**accepted_answer_stamp(twin, retained=True), **row}, twin.get(AFTER_ANSWER))
    return row


def assignment_excerpt(basis, source_index):
    """Keep the cited request and its identity active, with the whole source in scoped history."""
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION

    keys = ("source", "basis", "cited", "carried", "msg_id", "ts", "chat_id", "client_message_id",
            *PLACE_FACTS, "row_sha256", "source_task_id", "quiz_id", ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, ADDRESSED_REPLY, SOURCE_INSTALL, SOURCE_RECIPIENT)
    return {**{key: basis[key] for key in keys if key in basis}, "content": basis["cited"], SHARED_SOURCE: source_index}


def addressed_reply_place(row, refs):
    """The earlier addressed recipient of this exact row (``ADDRESSED_REPLY``, of a source with ``refs``), independent
    of the writer's present binding: Main, or a Project's own room; else ``None``."""
    from ouroboros.chat_chain import _FULL_DIGEST, parse_address

    fact = row.get(ADDRESSED_REPLY) if isinstance(row.get(ADDRESSED_REPLY), dict) else {}
    digest, place = str(fact.get("row_sha256") or ""), fact.get("destination")
    try:
        source = parse_address(str(fact.get("source") or ""))
    except ValueError:
        return None
    if not (_FULL_DIGEST.fullmatch(digest) and digest.startswith(source["row_sha256"])
            and str(source["chat_id"]) in refs.values() and row.get("row_sha256") == digest
            and (row.get("ts") == source["ts"] or fact.get("source") in refs)
            and isinstance(place, list) and len(place) == 2):
        return None
    if place == ["1", ""]:
        return place
    room, project = place
    return place if (isinstance(room, str) and room.isascii() and room.isdecimal() and room.lstrip("0") not in ("", "1")
                     and isinstance(project, str) and project) else None


def addressed_reply_descriptions(item, held):
    """Recorded names and Reply context of an exact held inbound row; never file staging or a history lookup."""
    from ouroboros.chat_uploads import answer_files

    raw = held.get("reply_to")
    locator = {key: raw[key] for key in ("address", "work_task_id") if raw.get(key)} if isinstance(raw, dict) else {}
    reply = held.get("_owner_reply_target") or item.get("reply_to") or locator
    files = answer_files(held.get("attachments"))
    return {**({"attachments": files} if files else {}), **({"reply_to": reply} if reply else {})}


def prior_source_text(row, address, current=None, *, condition=False):
    """A retained earlier source as a run in its own audience reads it: the whole message under ``address``, what it
    cited and the request cited from it now (``current``), its files and Reply as host context, never as current
    authority. ``""`` when it holds nothing to show. Files are named, never given (``answer_files``)."""
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, accepted_answer_stamp, answer_limits_text
    from ouroboros.chat_uploads import answer_files
    from ouroboros.chronicle_quotes import quote_in, separate_quote_spans

    text = row["content"] if isinstance(row.get("content"), str) else ""
    files, reply = answer_files(row.get("attachments")), row.get("reply_to")
    limits = answer_limits_text(row)
    if not (text.strip() or files or reply or limits):  # a message of files alone still names them
        return ""
    press, place = row.get("source") == "owner_press", row.get("source") == "place_owner"
    forward = row.get("source") == "owner_forward"
    said = ("recorded owner choice (the option label is not their words)" if press else
            "message the owner forwarded, whose first line says whose words follow" if forward else
            "owner words from their confirmed account in a place" if place else
            f"schedule text supplied by {row.get('supplier') or 'an unrecorded supplier'}, not owner words"
            if row.get("source") == "schedule_text" else "owner message")
    if forward:
        note = "It is kept for context: it sets no request, condition or consent of the owner's."
    elif condition:
        note = ("The separate instruction still governs where applicable in its original scope, unless superseded. "
                "It is not a new assignment or new permission for the current text.")
    else:
        note = ("Keep its applicable conditions in their original scope, unless superseded. "
                + ("The earlier choice is not an assignment or permission for the current text." if press else
                   "Its request is kept for context; its earlier consent does not authorize the current text."))
    at = accepted_answer_stamp(row, retained=True).get(ANSWER_ACCEPTED_AT)
    body = f"Earlier {said}; source: {address}. {note}" + (f" Accepted {at}." if at else "") + f"\n{text}"
    cited = row.get("cited")
    if not press and isinstance(cited, str) and cited.strip() and quote_in(cited, text):
        body += "\nPreviously cited passage:\n" + cited
    if not press and current and separate_quote_spans(cited, current, text):
        body += "\nPassage cited for the current assignment:\n" + current
    if files:
        body += "\n[Host-retained attachments]\n" + json.dumps(files, ensure_ascii=False)
    if isinstance(reply, dict) and reply:
        from ouroboros.reply_source import quote_context

        target = {**reply, **({"attachments": answer_files(reply["attachments"])} if reply.get("attachments") else {})}
        body += quote_context(target)
    return body + ("\n" + limits if limits else "")


def earlier_source_items(record, corpus, addresses, destination, install, *, schedule_id):
    """Each earlier source of a definition as its run reads it (``prior_source_text``): its text in its own audience, else
    only that it is kept. One more item stands for stored sources that were given to another recipient."""
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_TEXT

    prior, items = record.get("prior_owner_corpus") or [], []
    excerpts = {row[SHARED_SOURCE]: row.get("cited") for row in corpus
                if isinstance(row, dict) and type(row.get(SHARED_SOURCE)) is int}
    if any(isinstance(row, dict) and SOURCE_RECIPIENT in row
           and not assignment_source_in_scope(row, addresses, destination, install) for row in corpus):
        addresses = {**addresses, "carried": ({}, False)}
    for index, (refs, condition) in addresses.items():
        row = prior[index] if refs else {}
        show = bool(refs) and assignment_source_in_scope(row, addresses, destination, install)
        body = show and prior_source_text(row, next((ref for ref in refs if ref.startswith("row:")), next(iter(refs))),
                                          excerpts.get(index), condition=condition)
        items.append({"source": SCHEDULE_TEXT, "schedule_id": schedule_id,
                      "field": f"{PRIOR_ASSIGNMENT_SOURCE}:{index}", "supplier": PRIOR_ASSIGNMENT_SOURCE,
                      **({"supplied_at": at} if show and (at := row.get("ts") or row.get("supplied_at")) else {}),
                      "content": body or ("An earlier source is retained outside this view. Its applicable limits still "
                                          "stand. If their scope is unclear, do not assume permission.")})
    return items


def assignment_source_refs(row):
    """Room-qualified references recorded by the owner-input carriers, never a bare room or equal words."""
    from ouroboros.chat_chain import parse_address
    from ouroboros.owner_words import row_ref

    chat = row.get("chat_id")
    stored_room = "" if chat in (None, "") else str(chat)
    refs = {}
    for ref in (str(row.get("msg_id") or "").removeprefix("msg "), row_ref(row)):
        if ref.startswith("row:"):
            try:
                address = parse_address(ref)
            except ValueError:
                return {}
            digest = str(row.get("row_sha256") or "")
            if digest and not digest.startswith(address["row_sha256"]):
                return {}
            room = str(address["chat_id"])
        elif ref.startswith("chat "):
            room, sep, client = ref[5:].partition(" / ")
            if not (sep and client.strip() and room.isascii() and room.removeprefix("-").isdigit()):
                continue
        else:
            continue
        if (stored_room and room != stored_room) or (refs and room not in refs.values()):
            return {}
        refs[ref] = room
    return refs


def _source_keys(row):
    """Compare host-recorded coordinates, not the spelling of references."""
    return {("row", int(room), ref.partition("@")[2]) if ref.startswith("row:")
            else ("chat", int(room), ref.partition(" / ")[2])
            for ref, room in assignment_source_refs(row).items()}


def _citation_source_matches(row, citation):
    """True: same source; False: distinct source or text; None: equal text, unresolved identity."""
    from ouroboros.chat_chain import _FULL_DIGEST

    left, right = (str(item.get("row_sha256") or "") for item in (row, citation))
    left, right = (value if _FULL_DIGEST.fullmatch(value) else "" for value in (left, right))
    if left and right and left != right:
        return False
    stores = (row.get("relay_source_root") or "", citation.get("relay_source_root") or "")
    installs = (row.get(SOURCE_INSTALL), citation.get(SOURCE_INSTALL))
    if (all(installs) and installs[0] != installs[1]) or stores[0] != stores[1]:
        return None if row.get("content") == citation.get("content") else False
    mine, theirs = _source_keys(row), _source_keys(citation)
    if any(digest and any(kind == "row" and not digest.startswith(suffix.partition("#")[2])
                          for kind, _, suffix in keys) for digest, keys in ((left, theirs), (right, mine))):
        return False
    if left and right:
        return not (row.get("ts") and citation.get("ts") and row["ts"] != citation["ts"])
    if row.get("content") != citation.get("content"):
        return False
    verdicts = {a[1] == b[1] and (a[2] == b[2] if a[0] == "chat" else
                                  a[2].startswith(b[2]) or b[2].startswith(a[2]))
                for a in mine for b in theirs if a[0] == b[0]}
    return verdicts.pop() if len(verdicts) == 1 else None


def _source_aliases(row):
    """Index a full digest, typed client identity, or row position; comparing a position still checks its digest."""
    from ouroboros.chat_chain import _FULL_DIGEST

    aliases = {(kind, room, value.partition("#")[0] if kind == "row" else value)
               for kind, room, value in _source_keys(row)}
    if _FULL_DIGEST.fullmatch(digest := str(row.get("row_sha256") or "")):
        aliases.add(("sha256", digest))
    return aliases


def scoped_excerpt_refs(row):
    """Exact aliases common to admitted and retained projections of a scoped source, never a match by words."""
    from ouroboros.chat_chain import _FULL_DIGEST

    if not isinstance(row, dict):
        return set()
    if row.get("source") == "schedule_text":  # a definition's own text, under its id and field
        return {f"schedule {row['schedule_id']} {row.get('field')}"} if row.get("schedule_id") else set()
    refs = set(assignment_source_refs(row))
    if _FULL_DIGEST.fullmatch(digest := str(row.get("row_sha256") or "")):
        refs.add(f"row-sha256:{digest}")
    place = tuple(row.get(key) for key in PLACE_FACTS[:2])
    if all(isinstance(item, str) and item for item in place):
        refs.add("place:" + json.dumps(place, ensure_ascii=False))
    return refs


def schedule_id_error(schedule_id: str) -> str:
    text = str(schedule_id or "").strip()
    if not text:
        return ""
    if not _SCHEDULE_ID_RE.match(text) or ".." in text:
        return "schedule id must be a single URL-safe token"
    return ""


def schedule_slug(*parts: str) -> str:
    raw = "-".join(str(part or "") for part in parts)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-._")
    if not slug or not slug[0].isalnum():
        slug = "schedule-" + slug
    if len(slug) <= 81:
        return slug
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{slug[:70].rstrip('-._')}-{digest}"


def cron_error(expr: str) -> str:
    text = str(expr or "").strip()
    if len(text.split()) != 5:
        return "cron schedules require a 5-field expression"
    try:
        from croniter import croniter

        croniter(text, datetime.datetime.now(datetime.timezone.utc)).get_next(datetime.datetime)
        return ""
    except Exception as exc:
        return f"invalid cron expression: {type(exc).__name__}: {exc}"


def timezone_error(name: str) -> str:
    text = str(name or "").strip()
    if not text:
        return ""
    try:
        ZoneInfo(text)
        return ""
    except Exception as exc:
        return f"invalid timezone: {type(exc).__name__}: {exc}"


NO_END = "never"  # how the schedule tools say and take "no end"; a stored row and the HTTP API leave ``until`` out
_UNTIL_INSTANT = re.compile(
    r"(?P<minute>[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2})"
    r"(?::(?P<second>[0-9]{2})(?:\.(?P<fraction>[0-9]{1,6}))?)?"
    r"(?P<offset>Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def normalize_until(value: Any) -> str:
    """A recurring schedule's end as its row stores it beside ``timezone``: a UTC ISO instant, or "" for no end.

    ValueError says what to fix. A time without its offset, a bare date or other text is never read as some instant,
    and never as no end."""
    text = "" if value is None else value.strip() if isinstance(value, str) else None
    if text == "":
        return ""
    if match := _UNTIL_INSTANT.fullmatch(text or ""):
        minute, second, fraction, offset = match.groups()
        # Pad instead of truncating: Python 3.10 accepts only three or six fractional digits.
        iso = f"{minute}:{second or '00'}.{(fraction or '').ljust(6, '0')}{'+00:00' if offset == 'Z' else offset}"
        try:
            return datetime.datetime.fromisoformat(iso).astimezone(datetime.timezone.utc).isoformat()
        except (ValueError, OverflowError):
            pass
    raise ValueError("until must be an ISO 8601 instant with its UTC offset (example: 2026-08-19T18:00:00+03:00), "
                     f"not {str(value)[:80]!r}")


def until_refusal(request: Any) -> str:
    """Why a client must not send a schedule's ``until`` to this core, or "" when it may.

    An older core drops a field it does not know in silence and would keep the series endless, so the core's own
    published contract (``request("GET", "/api/contract")``) has to show that every request shape of
    ``POST /api/schedules`` takes ``until``. A contract that cannot be read or does not describe that request tells
    nothing, and refuses too."""
    try:
        document = request("GET", "/api/contract")
        [entry] = [item for item in document["http"] if (item["method"], item["path"]) == ("POST", "/api/schedules")]
        shapes = [document["schemas"][name]["properties"] for name in entry["request"]["schemas"]]
        if not shapes or not all(isinstance(shape, dict) for shape in shapes):
            raise ValueError("no request shape for POST /api/schedules")
    except Exception as exc:  # noqa: BLE001 - unreachable, refused or malformed: each leaves the end unconfirmed
        return (f"nothing was sent: this server's contract could not confirm that it keeps until "
                f"({type(exc).__name__}: {str(exc)[:200]}); update that Ouroboros, then add the schedule again")
    if all("until" in shape for shape in shapes):
        return ""
    return ("nothing was sent: this server's POST /api/schedules takes no until and would run the schedule without its "
            "end; update that Ouroboros, then add the schedule again")


WATCH_TRIGGER_KEYS = ("type", "tool", "mode", "interval_minutes", "max_runs", "label", "path")
_WATCH_FIELDS = ("tool", "arguments", "label", "interval_minutes", "max_runs", "mode", "path", "equals")
_WATCH_MODES = ("change", "equals", "key", "windows")
_WATCH_TOOL = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_WATCH_EXAMPLE = ('{"tool": "<a read tool>", "arguments": {...}, "label": "What is watched", "interval_minutes": 15, '
                  '"mode": "change"}')
_WATCH_MAX_ARGS_BYTES = 8192
_WATCH_MAX_INTERVAL, _WATCH_MAX_RUNS, _WATCH_MAX_PATH, _WATCH_SCALAR_CHARS = 43200, 10000, 16, 200


def watch_json_key(value: Any) -> str:
    """Stable key for exact watch arguments and the reader's persisted fingerprints."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str)


def _watch_count(value: Any, what: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"watch.{what} must be an integer from {low} to {high}")
    return value


def _watch_scalar(value: Any) -> bool:
    return (value is None or isinstance(value, (bool, int)) or (isinstance(value, float) and math.isfinite(value))
            or (isinstance(value, str) and len(value) <= _WATCH_SCALAR_CHARS))


def normalize_watch(spec: Any, current: Any = None, private: Any = None) -> dict[str, Any]:
    """``{"trigger", "arguments", "equals"?, "rebind"}`` for a requested watch, or ValueError saying what to fix.

    ``current``/``private`` are the row's present trigger and private part: a partial edit keeps what it does not
    name. ``rebind`` is True when the read itself (tool or arguments) is new, which needs the owner's words."""
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"watch must be an object, for example {_WATCH_EXAMPLE}")
    if unknown := sorted(set(spec) - set(_WATCH_FIELDS)):
        raise ValueError(f"watch has unknown field(s) {unknown}; allowed: {', '.join(_WATCH_FIELDS)}")
    old = current if isinstance(current, dict) and current.get("type") == "watch" else {}
    kept = private if old and isinstance(private, dict) else {}
    if not old and (missing := [key for key in ("tool", "arguments", "label", "interval_minutes", "mode")
                                if key not in spec]):
        raise ValueError(f"a new watch needs {', '.join(missing)}, for example {_WATCH_EXAMPLE}")
    if old and ("tool" in spec) != ("arguments" in spec):
        raise ValueError("change watch.tool and watch.arguments together: the host binds that exact read")
    tool, arguments = spec.get("tool", old.get("tool")), spec.get("arguments", kept.get("arguments"))
    if not isinstance(tool, str) or not _WATCH_TOOL.fullmatch(tool):
        raise ValueError("watch.tool must be the exact name of one skill or MCP read, as list_available_tools shows it")
    if not isinstance(arguments, dict):
        raise ValueError("watch.arguments must be an object with that tool's real argument values")
    try:
        size = len(watch_json_key(arguments).encode("utf-8"))
    except (TypeError, ValueError):
        raise ValueError("watch.arguments must be plain JSON") from None
    if size > _WATCH_MAX_ARGS_BYTES:
        raise ValueError(f"watch.arguments is {size} bytes; keep it within 8 KiB ({_WATCH_MAX_ARGS_BYTES} bytes)")
    label = spec.get("label", old.get("label"))
    if not isinstance(label, str) or not 3 <= len(label.strip()) <= 120 or "\n" in label.strip():
        raise ValueError("watch.label must name the specific subject in 3-120 characters on one line")
    mode = spec.get("mode", old.get("mode"))
    if mode not in _WATCH_MODES:
        raise ValueError(f"watch.mode must be one of {', '.join(_WATCH_MODES)}")
    trigger = {"type": "watch", "tool": tool, "mode": mode,
               "interval_minutes": _watch_count(spec.get("interval_minutes", old.get("interval_minutes")),
                                                "interval_minutes", 1, _WATCH_MAX_INTERVAL),
               "max_runs": _watch_count(spec.get("max_runs", old.get("max_runs", 1)), "max_runs", 0, _WATCH_MAX_RUNS),
               "label": label.strip()}
    # A supplied path is validated, never defaulted through falseness: 0, false, "" or {} would silently widen
    # the watch to the whole answer. Only an omitted path (and a row that stored none) means the whole answer;
    # [] and [0] stay the caller's explicit choices.
    if "path" in spec:
        path = spec["path"]  # supplied as-is, a null included: validation, never a quiet default
    elif (path := old.get("path")) is None:
        path = []
    if not isinstance(path, list) or len(path) > _WATCH_MAX_PATH or not all(
            (isinstance(step, str) and 0 < len(step) <= 128) or (type(step) is int and step >= 0) for step in path):
        raise ValueError(f"watch.path must be a list of at most {_WATCH_MAX_PATH} keys (strings) or indexes (integers >= 0)")
    if path:
        trigger["path"] = list(path)
    out = {"trigger": trigger, "arguments": copy.deepcopy(arguments),
           "rebind": not old or tool != old.get("tool") or watch_json_key(arguments) != watch_json_key(kept.get("arguments"))}
    if mode == "equals":
        if "equals" not in spec and not (old.get("mode") == "equals" and "equals" in kept):
            raise ValueError("watch.mode 'equals' needs watch.equals: the JSON value (string, number, true, false "
                             "or null) the selected field must reach")
        target = spec["equals"] if "equals" in spec else kept["equals"]
        if not _watch_scalar(target):
            raise ValueError(f"watch.equals must be a JSON scalar (strings up to {_WATCH_SCALAR_CHARS} characters)")
        out["equals"] = target
    elif "equals" in spec:
        raise ValueError("watch.equals applies only to mode 'equals'")
    return out


def watch_definition_error(record: dict[str, Any]) -> str:
    """Why a stored watch definition cannot run, or empty (the lifecycle writer's check)."""
    trigger, private = record.get("trigger"), record.get("watch")
    if not isinstance(trigger, dict) or set(trigger) - set(WATCH_TRIGGER_KEYS) or not isinstance(private, dict):
        return "a watch trigger needs its private bound read"
    try:
        spec = {key: trigger[key] for key in _WATCH_FIELDS if key in trigger}
        checked = normalize_watch({**spec, "arguments": private.get("arguments"),
                                   **({"equals": private["equals"]} if "equals" in private else {})})
    except ValueError as exc:
        return str(exc)
    if checked["trigger"] != trigger or not isinstance(private.get("binding"), dict) or not private["binding"]:
        return "a watch trigger must be complete and bound by the host"
    return ""


def recorded_press(value: Any) -> list | None:
    """The stable identity of one recorded choice — a press my human made — as the watch stores it in
    ``bound_by`` (``tools.followup_trigger``): its accepted submission key, or the asking task and quiz.
    ``None`` for anything that is not an identifiable press (a direct request, an answer with words)."""
    from ouroboros.answer_facts import ANSWER_SUBMISSION, OWNER_PRESS

    if not isinstance(value, dict) or value.get("source") != OWNER_PRESS:
        return None
    if key := value.get(ANSWER_SUBMISSION):
        return ["submission", key]
    if (asker := value.get("source_task_id")) and (quiz := value.get("quiz_id")):
        return ["quiz", asker, quiz]
    return None


def owner_door_intent(project_id: object = "") -> dict:
    """The resource the owner's Schedules door gives a schedule: the named room's current folder,
    else Main's system repo. A chat address never selects a room."""
    pid = str(project_id or "").strip()
    return {"kind": "room_default", "project_id": pid} if pid else {"kind": "system_repo"}


RESOURCE_INTENT_KINDS = frozenset({"system_repo", "explicit_none", "explicit_resource", "room_default"})


def recorded_resource_intent(record) -> dict | None:
    """The resource a task's own positive facts record: a stamped intent of a known kind, else its folder (a
    ``workspace_root``, its metadata's, or an external contract root), else the system repo its contract names;
    ``None`` when they name none. A chat address or a missing workspace never establishes one. Read for a stored
    record (a follow-up's origin, ``schedule_occurrence``) and for a living author (``followup``) alike."""
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    intent = record.get("resource_intent") or metadata.get("resource_intent")
    if isinstance(intent, dict) and intent.get("kind") in RESOURCE_INTENT_KINDS:
        return copy.deepcopy(intent)
    contract = record.get("task_contract") if isinstance(record.get("task_contract"), dict) else {}
    workspace = contract.get("workspace") if isinstance(contract.get("workspace"), dict) else {}
    root = str(record.get("workspace_root") or metadata.get("workspace_root")
               or (workspace.get("root") if workspace.get("mode") == "external" else "") or "")
    if root:
        return {"kind": "explicit_resource", "root": root}
    return {"kind": "system_repo"} if workspace.get("mode") == "system_repo" else None
