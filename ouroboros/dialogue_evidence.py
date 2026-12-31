"""Room evidence over the canonical history, progress and addressed mailbox.

This is a read projection, not another dialogue store. Immutable copies belong
in the existing task source-handle custody, exactly like operative plan specs.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import cached_property
from hashlib import sha256
import json
import pathlib
import sqlite3
from typing import Any, NamedTuple

from ouroboros.project_dialogue import entry_matches_source_ref, opening_input, opening_view, project_origin_rows
from ouroboros.projects_registry import RoomResolver
from ouroboros.store import StoreError, acquisition_budget
from ouroboros.store_bindings import one_read
from ouroboros.utils import utc_now_iso

# Structural producer fields, not a semantic selection of what counts as an
# instruction. Binary media is deliberately represented by its delivered name.
_ROW_FACTS = (
    "ts", "chat_id", "direction", "type", "source", "task_id", "parent_task_id",
    "root_task_id", "client_message_id", "msg_id", "sender_label", "sender_session_id",
    "source_task_id", "relayed_from_task_id", "provenance", "client_surface",
    "status", "reason_code", "outcome", "outcome_axes", "terminal_host_notice", "task_terminal_status", "summary_kind",
    "lifecycle", "quiz", "actions", "title", "filename", "caption", "mime",
    "project_origin_projection", "presence_provenance", "presence_contact", "attachment_gap",
    "reply_to", "relay", "reply_to_relay",  # the host-resolved relations: what a row replies to, the owner words a relay quotes
    "text_placeholder", "notice",  # a host notice's code, step and raw details (its text is only the phrase)
)


def _row_projection(row: dict, stream: str, ordinal: int, root: Any = None, *, pos: int | None = None,
                    lineage: dict | None = None) -> dict:
    from ouroboros.dialogue_provenance import reaction_fact, reaction_note, row_author
    from ouroboros.host_notice import project_notice_skill, project_notice_words
    from ouroboros.presence_message_facts import forwarded_by

    result = {key: row[key] for key in _ROW_FACTS if key in row}
    result.update(stream=stream, source_ordinal=ordinal)
    result["text"] = (project_notice_words(row) if project_notice_skill(row)
                      else str(row.get("content", row.get("text", "")) or ""))
    transport = row.get("transport") if isinstance(row.get("transport"), dict) else {}
    if fact := reaction_fact(transport.get("message")):
        # A typed reaction keeps its exact fact, who acted and a receipt's state beside the row's own words
        # (none, unless a receipt sent some), with the shared non-speech words every room reader shows.
        receipt = row.get("type") == "presence_delivery"
        actor, delivery = (transport.get(key) if isinstance(transport.get(key), dict) else {} for key in ("actor", "delivery"))
        result["reaction"] = {"fact": dict(fact), "actor_kind": "ouroboros" if receipt else str(actor.get("kind") or ""),
                              **({"state": str(delivery.get("state") or "")} if receipt else {}), "words": reaction_note(row)}
    # One attribution source, the row's own fields: a quiz answer is the Owner's, a letter
    # about it is the host's, any other mailbox delivery keeps its own provenance, every other
    # row is signed by its fields and, for a chat row with a stream position, by the
    # activation's lineage epoch.
    letter = stream == "mailbox" and row.get("kind") in {"quiz_answer", "quiz_closed"}
    if row.get("text_placeholder") is True or letter:
        result["author"] = "host"  # a file-only placeholder or a card's letter is not the owner's words
    elif stream == "mailbox" and row.get("type") != "quiz_answer":
        result["author"] = str(row.get("provenance") or f"{forwarded_by(row)}Owner")
    else:  # the epoch's rule needs the row's stream position; the places' owner snapshot never does
        keywords = dict(lineage or {}) if pos is not None else {"owner_accounts": (lineage or {}).get("owner_accounts")}
        author = row_author(row, pos=pos, **keywords)
        if pos == -1 and author.get("lineage") == "unrecorded":
            from ouroboros.chat_references import LINEAGE_UNREAD_AUTHOR
            result["author"] = LINEAGE_UNREAD_AUTHOR
        else:
            result["author"] = author["label"]
    # Payload bytes are never interpreted as dialogue. Existing attachment
    # manifests carry the owner-visible file names alongside custody handles.
    attachments = row.get("attachment_manifest")
    if row.get("attachment_manifest_ref") and root is not None:
        from ouroboros.artifacts import resolve_attachment_manifest
        try:
            attachments = resolve_attachment_manifest(root, str(row.get("task_id") or ""), row)
        except (OSError, ValueError) as exc:
            result["attachment_gap"] = type(exc).__name__
    if not attachments:
        attachments = row.get("attachments")  # the accepted row's upload metadata before any task stages it
    if isinstance(attachments, list):
        result["attachments"] = [
            {key: item[key] for key in ("label", "name", "filename", "original_filename", "mime", "size", "sha256",
                                       "status", "reason", "unavailable") if key in item}
            for item in attachments if isinstance(item, dict)
        ]
    return result


def _opening_evidence(result, typed):
    """One typed card input; the raw bubble stays available as display, not submitted words."""
    if not typed:
        return
    display = result.setdefault("display_text", result["text"])
    result["source_input"] = typed
    if (result.get("type") == "quiz_answer" and result.get("source") in (None, "", "owner_quiz_answer")
            and result.get("direction") == "system"):
        return  # The physical quiz record already carries its frame, author and accepted block.
    view = opening_view({"text": display, "source_input": typed})
    result["text"] = view["text"]
    if view["source"] in {"owner_press", "owner_card_input"}:
        result["author"] = "host"


class EvidenceRooms(RoomResolver):
    """One lazy placement read for a capture, including its failure. A display's last
    known map cannot prove that a task still belongs where its row was written."""

    def __init__(self, root):
        super().__init__(root, current=True, indexed=True)

    @cached_property
    def bindings(self):
        if self.complete:
            try:
                with acquisition_budget(0):
                    return super().bindings
            except (StoreError, OSError, ValueError, sqlite3.Error):
                self.complete = False
        raise StoreError("Task bindings unavailable for this capture")

    def binding_chat(self, task_id):
        chat = super().binding_chat(task_id)
        if not chat and task_id in self.bindings:
            raise StoreError("Unconfirmed task binding")
        return chat

    def warm(self, task_ids):
        try:
            return self.complete and super().warm(task_ids)
        except StoreError:
            return False  # The rule can still prove individual rows, including direct bindings.


def _progress_source(root: pathlib.Path, chat_id: int, rooms: RoomResolver) -> tuple[list, dict]:
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import ROOM_RULE_GAPS, room_rows

    upper = ds.stream_end(root, "progress")
    coverage = ds.range_coverage(root, "progress", upper=upper)
    placement = set()
    rows = [entry.row for entry in room_rows(root, chat_id, stream="progress", upper=upper,
                                            gaps=placement, resolver=rooms)] if upper else []
    gaps = []
    if coverage["pending"]:
        gaps.append({"kind": "history_importing", "detail": "Dialogue history is still importing"})
    if coverage["mismatch"]:
        gaps.append({"kind": "history_import_failed", "detail": "A segment could not be imported"})
    if coverage["gaps"]:
        gaps.append({"kind": "recorded_invalid_intervals", "count": coverage["gaps"]})
    gaps.extend({"kind": kind, "detail": ROOM_RULE_GAPS.get(kind, kind)} for kind in sorted(placement))
    return rows, {"generations": ([{"path": str(ds.path(root)), "size": upper}] if upper else []),
                  "gaps": gaps, "snapshot_stable": coverage["imported"]}


def _physical_key(ref: dict) -> tuple:
    return ref["chat_id"], ref["ts"], ref["row_sha256"]


def _attachment_receipt_id(row: dict) -> str:
    if row.get("direction") != "in" or row.get("attachment_manifest") or row.get("attachment_manifest_ref"):
        return ""
    value = row.get("client_message_id")
    return "" if value is None else str(value)  # the receipt key, not a rewrite of the original id


def _quiz_answer_key(row: dict, chat_id: int) -> tuple | None:
    """Only a canonical accepted quiz answer may have several physical history writes for one decision."""
    if row.get("type") != "quiz_answer" or row.get("source") != "owner_quiz_answer" or row.get("direction") != "system":
        return None
    task, quiz = row.get("task_id"), row.get("quiz")
    if not isinstance(quiz, dict) or quiz.get("state") != "answered":
        return None
    qid, request, stamp = (quiz.get(key) for key in ("quiz_id", "request_id", "answered_at"))
    if (not all(isinstance(value, str) and value for value in (task, qid, request, stamp))
            or row.get("client_message_id") != f"quiz_answer:{task}:{qid}" or row.get("ts") != stamp):
        return None
    # Read retries by their producer's identity and the immutable quiz snapshot, not by caption or client id alone.
    decision = {key: value for key, value in quiz.items() if key not in {"delivery", "discharged_at"}}
    return chat_id, task, json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _question_letter(entry: dict, reader: str) -> tuple[str, str, dict]:
    """``(asking task, quiz id, recorded block)`` of a letter that brings a card's answer or closure, as its writer
    addressed it. A typed delivery names both: the letter's id and block must say the same, and a typed closure goes
    to the asking task alone. Without one the id alone speaks, in the forms written so: ``<kind>:<quiz>`` to the asking
    task itself, ``quiz_closure:<asker>:<quiz>`` to its Continue. Any other letter proves neither: both are ``""``."""
    kind, sent = entry["kind"], str(entry.get("msg_id") or "")
    if "quiz_delivery" in entry:
        typed = entry["quiz_delivery"] if isinstance(entry["quiz_delivery"], dict) else {}
        asker, quiz_id, block = (typed.get(key) for key in ("task_id", "quiz_id", "answer_snapshot"))
        block = block if isinstance(block, dict) else {}
        answer = kind == "quiz_answer"
        proven = (asker and quiz_id and block.get("quiz_id") == quiz_id and (answer or asker == reader)
                  and sent == (f"{kind}:{asker}:{quiz_id}" if answer else f"{kind}:{quiz_id}"))
        return (asker, quiz_id, block) if proven else ("", "", block)
    form, *names = sent.split(":")
    if all(names) and (form, len(names)) == (kind, 1):
        return reader, names[0], {}
    if all(names) and (kind, form, len(names)) == ("quiz_closed", "quiz_closure", 2):
        return names[0], names[1], {}
    return "", "", {}


def _letter_decision(rows: list[dict], kind: str, asker: str, quiz_id: str, block: dict) -> dict | None:
    """The room's own record of the decision a letter brings: the typed row exactly as the one writer of my human's
    answers, or of their closures, leaves it. A row that only shows the same card is not it, nor is one that records
    another decision than the letter's block, as between rewrites of one answer (``_quiz_answer_key``)."""
    source, state = ("owner_quiz_answer", "answered") if kind == "quiz_answer" else ("owner_question_close", "closed")
    canonical = {"type": kind, "direction": "system", "source": source, "task_id": asker,
                 "client_message_id": f"{kind}:{asker}:{quiz_id}"}
    decided = ("state", "request_id", "answered_at", "answered_index", "comment", "closed_at")
    for row in rows if asker else ():
        quiz = row.get("quiz")
        if (all(row.get(key) == value for key, value in canonical.items())
                and isinstance(quiz, dict) and (quiz.get("quiz_id"), quiz.get("state")) == (quiz_id, state)
                and (not block or all(quiz.get(key) == block.get(key) for key in decided))):
            return row
    return None


def _letter_text(entry: dict, reader: str, asker: str, quiz_id: str, block: dict) -> str:
    """A letter whose decision this room does not record, for a mind that is not its addressee: under the names of its
    addressee and, where the letter proves them, of the card and the task that asked. An answer's typed copy is told
    anew, without what only the addressee acts on (the reply address, an outside contact, this delivery's route) or
    where its files lie. A closure, and an answer older than such copies, never held any of that and keep their text."""
    if entry["kind"] == "quiz_closed" or asker and not block:
        text = entry.get("text") or ""
    elif block.get("state") == "answered":
        from ouroboros.chat_uploads import public_quiz_block
        from ouroboros.owner_quiz import recorded_answer_frame

        told = {key: value for key, value in public_quiz_block(block).items() if key not in {"reply_to", "presence_contact"}}
        text = recorded_answer_frame(told, asker=asker, model_input=True)
    else:
        text = "It brought a card's answer with no proven copy of it; the letter's own text stays in that mailbox."
    about = f" about quiz {quiz_id} of task {asker}" if asker else ""
    return f"[Host letter to task {reader}{about}]\n{text}"


@one_read()
def read_room_source(drive_root: Any, chat_id: int, *, task_id: str = "",
                     mailbox_root: Any = None, with_rows: bool = True, projects: dict | None = None,
                     resolver: EvidenceRooms | None = None) -> dict | None:
    """Capture all retained room rows, independent of consolidation cursors.

    Each JSON record occupies one line even for readers that split on Unicode
    line endings. Decoding it recovers the original text.
    Missing generations remain explicit coverage facts, never invented history.
    ``with_rows=False`` (a Plan capture, which reads the text and its facts) skips
    decoding the text back into ``rows``, which then stays the header's count. A plan shares its
    ``projects`` (reservations by chat) with its related-room pointers, and the resolver with its owner words.
    """
    from ouroboros.chat_chain import ROOM_RULE_GAPS, format_address, lineage_positions, row_address  # D06->D15 is lazy-only
    from ouroboros.chronicle_import import row_lineage
    from ouroboros.memory import Memory, _history_timestamp

    root, chat_id = pathlib.Path(drive_root), int(chat_id)
    if chat_id < 0:
        return None
    rooms = resolver if resolver is not None else EvidenceRooms(root)
    if projects is None:
        projects = rooms.index.by_chat
    known = chat_id in projects or chat_id in {0, 1}
    lineage = row_lineage(root) if known else None
    coordinates = {} if lineage is None or lineage.get("lineage_epoch") else None
    rows, coverage = Memory(root).read_chat_generations(room_id=chat_id, room_resolver=rooms, coordinates=coordinates)
    if not known and not rows and not coverage["gaps"]:
        return None
    if lineage is None:
        lineage = row_lineage(root)
    positions = {}
    if coordinates and lineage.get("lineage_epoch"):
        positions = lineage_positions(root, rows, coordinates, stable=coverage["snapshot_stable"])
        if -1 in positions.values():
            kind = "lineage_positions_unknown"
            coverage["gaps"].append({"kind": kind, "detail": ROOM_RULE_GAPS[kind]})
    del coordinates
    from ouroboros.chat_annotations import addressed_chat_annotations
    # Only rows needing the attachment fallback can use these receipts.
    annotations = addressed_chat_annotations(root, message_ids={_attachment_receipt_id(row) for row in rows} - {""},
                                             placement_gaps=coverage["gaps"])
    from ouroboros.chat_references import projected_reply_fields
    source_rows, visibility = [], {}
    physical, quiz_answers, owner_deliveries = {}, set(), {}

    def include_owner_source(projected, key):
        message = projected.get("client_message_id")
        if task_id and projected.get("direction") == "in" and message:
            owner_deliveries.setdefault(f"{message}:{task_id}", {})[key] = projected

    for row in rows:
        address = row_address(row)
        key = _physical_key(address)
        if key in physical:
            continue  # one physical row even if its identical bytes were imported twice
        physical[key] = None
        if (answer := _quiz_answer_key(row, address["chat_id"])) is not None:
            if answer in quiz_answers:
                continue  # the canonical history still retains each physical write
            quiz_answers.add(answer)
        pos = positions.get(id(row))
        display_address = format_address(address)
        if receipt_id := _attachment_receipt_id(row):
            annotation = annotations.get((address["chat_id"], receipt_id, display_address), {})
            if isinstance(annotation.get("attachment_manifest"), list):
                row = {**row, "attachment_manifest": annotation["attachment_manifest"]}
        fields = _row_projection(row, "chat", len(source_rows) + 1, root, pos=pos, lineage=lineage)
        fields["row_address"] = display_address
        projected = projected_reply_fields(root, chat_id, row, fields, visibility=visibility)
        physical[key] = projected, opening_input(row, root)
        source_rows.append(projected)
        include_owner_source(projected, key)
    # Pre-existing accepted blocks are another retained projection of the same
    # quiz producer. Recover them where still available; never call an old ask
    # currently open merely because its lifecycle projection was evicted.
    from ouroboros.owner_quiz import quiz_states
    answered = {(str(row.get("task_id") or ""), str((row.get("quiz") or {}).get("quiz_id") or ""))
                for row in rows if row.get("type") in {"quiz_answer", "quiz_closed"}}
    states = {}
    quiz_gaps = []
    for row in rows:
        if row.get("type") != "quiz" or not isinstance(row.get("quiz"), dict):
            continue
        tid, qid = str(row.get("task_id") or ""), str(row["quiz"].get("quiz_id") or "")
        if not tid or (tid, qid) in answered:
            continue
        if tid not in states:
            states[tid] = quiz_states(root, tid)
        block = states[tid].get(qid)
        if not block:
            quiz_gaps.append({"kind": "quiz_lifecycle_unavailable", "task_id": tid, "quiz_id": qid})
        elif block.get("state") in {"answered", "closed"}:
            kind = "quiz_answer" if block["state"] == "answered" else "quiz_closed"
            source_rows.append(_row_projection({"task_id": tid, "quiz": block, "type": kind,
                "direction": "system", "source": ("owner_quiz_answer" if kind == "quiz_answer"
                    else "owner_question_close" if block.get("closed_actor") == "owner" else "model_question_close"),
                "ts": block.get("answered_at", block.get("closed_at")),
                "client_message_id": f"{kind}:{tid}:{qid}"}, "retained_quiz_projection", len(source_rows) + 1, root))
            answered.add((tid, qid))
    coverage["gaps"].extend(quiz_gaps)
    from ouroboros.answer_facts import retained_reads_more

    origin_gaps = set()
    try:
        origins = (project_origin_rows(root, chat_id, snapshot=rooms.index.openings(root, chat_id), gaps=origin_gaps)
                   if chat_id in projects and rooms.complete else [])
    except StoreError as exc:  # the retained openings cannot be read now: a named gap, never "none retained"
        origins = []
        origin_gaps.add(f"The Project's retained openings could not be read now ({type(exc).__name__}).")
    for origin in origins:
        ref = origin["ref"]
        key = _physical_key(ref) if ref.get("row_sha256") else None
        if key in physical:
            current, saved = physical[key], origin.get("source_input")
            # The fuller reading of one opening stands; a sparse one never evicts it (``retained_reads_more``).
            if current is not None and saved and (not current[1] or retained_reads_more(current[1], saved)):
                physical[key] = current[0], saved
            continue
        if key is None and any(entry_matches_source_ref(row, [ref]) for row in rows):
            continue
        projected = _row_projection({**ref, "direction": "in", "text": origin["text"],
                                     "attachments": origin.get("attachments"), "source": origin.get("channel", ""),
                                     "text_placeholder": origin["text_placeholder"], "project_origin_projection": True},
                                    "retained_origin", len(source_rows) + 1)
        _opening_evidence(projected, origin.get("source_input"))
        if key is not None:
            projected["row_address"] = format_address(ref)
            include_owner_source(projected, key)
        source_rows.append(projected)
    for projected, typed in (row for row in physical.values() if row is not None):
        _opening_evidence(projected, typed)
    coverage["gaps"].extend({"kind": "origin_omission", "detail": gap} for gap in sorted(origin_gaps))
    progress, progress_coverage = _progress_source(root, chat_id, rooms)
    source_rows.extend(_row_projection(row, "progress", i, root) for i, row in enumerate(progress, 1))
    mailbox_coverage = {"included": bool(task_id), "complete": True}
    if task_id:
        from ouroboros.dialogue_store import annotation_sources
        from ouroboros.owner_mailbox import (
            KIND_CARD_INPUT, KIND_OWNER_TEXT, KIND_QUIZ_ANSWER, KIND_QUIZ_CLOSED, KIND_TASK_MESSAGE,
            deliver_task_message, drain_owner_entries,
        )
        entries = drain_owner_entries(pathlib.Path(mailbox_root or root), task_id, include_acknowledged=True,
                                      kinds={KIND_OWNER_TEXT, KIND_QUIZ_ANSWER, KIND_QUIZ_CLOSED, KIND_CARD_INPUT, KIND_TASK_MESSAGE},
                                      _read_status=mailbox_coverage)
        from ouroboros.project_dialogue import owner_message_ref_is_valid
        # One indexed uniqueness read for older id-only deliveries. The mailbox id is a delivery key,
        # never proof of which chat row supplied it. A partial view cannot pick the only row it happened to show.
        weak = {source["client_message_id"] for entry in entries if entry.get("kind") == KIND_OWNER_TEXT
                and "origin_message_ref" not in entry and not entry.get("origin_suppressed")
                for source in owner_deliveries.get(str(entry.get("msg_id") or ""), {}).values()}
        try:
            legacy = annotation_sources(root, weak)
        except (OSError, StoreError):
            legacy = {}
        for i, entry in enumerate(entries, 1):
            row, original = {**entry, "task_id": task_id}, None
            letter = entry.get("kind") in {KIND_QUIZ_ANSWER, KIND_QUIZ_CLOSED}
            if letter:
                # The room's typed row is the decision; its letter, to the asker or to that task's
                # Continue, is one more delivery of it, never a second answer. A letter that does not
                # prove such a row stands apart, as the host's own word.
                question = _question_letter(entry, task_id)
                original = _letter_decision(source_rows, entry["kind"], *question)
                if original is None:
                    row["text"] = _letter_text(entry, task_id, *question)
            if entry.get("kind") == KIND_TASK_MESSAGE:
                rendered = []
                deliver_task_message(entry, task_id, None, rendered.append)
                row["text"] = "\n".join(rendered)
            projected = _row_projection(row, "mailbox", i, mailbox_root or root)
            if entry.get("kind") == KIND_CARD_INPUT:
                _opening_evidence(projected, opening_input(row, root))
            if entry.get("kind") == KIND_OWNER_TEXT and not entry.get("origin_suppressed"):
                candidates = owner_deliveries.get(str(entry.get("msg_id") or ""), {})
                if "origin_message_ref" in entry:
                    ref = entry["origin_message_ref"]
                    if owner_message_ref_is_valid(ref) and ref.get("row_sha256"):
                        candidate = candidates.get(_physical_key(ref))
                        if candidate and ref["client_message_id"] == candidate["client_message_id"]:
                            original = candidate
                elif len(candidates) == 1:
                    (key, candidate), = candidates.items()
                    if legacy.get((key[0], candidate["client_message_id"])) == (key[0], candidate["row_address"]):
                        original = candidate
            if original is not None:
                if letter or projected["text"] == original.get("display_text", original["text"]):
                    projected.pop("text")  # The same decision, or the same proven source id and exact bytes.
                original.setdefault("mailbox_deliveries", []).append(projected)
            else:
                source_rows.append(projected)
    seen, unique = set(), []
    for row in source_rows:
        identity = str(row.get("client_message_id") or row.get("msg_id") or "")
        # A repeat is the same id within one stream; across streams an id alone proves nothing.
        key = ((row["stream"], str(row.get("task_id") or ""), identity)
               if identity and row["stream"] not in {"chat", "retained_origin"} else None)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        unique.append(row)

    def order(row):
        try:
            return _history_timestamp(row.get("ts"))
        except ValueError:
            return datetime.min.replace(tzinfo=timezone.utc)

    unique.sort(key=order)  # Stable ties preserve source generation/row order.
    source_coverage = {"chat": coverage, "progress": progress_coverage, "mailbox": mailbox_coverage}
    if not coverage.get("generations"):
        source_coverage["room_gap"] = "no_chat_generations"
    elif not unique:
        source_coverage["room_gap"] = "no_retained_room_rows"
    if any(not row.get("ts") for row in unique):
        source_coverage["ordering_gap"] = "rows_without_timestamps_keep_source_order"
    label = str((projects.get(chat_id) or {}).get("name") or ("Main" if chat_id == 1 else f"Chat {chat_id}"))
    # Physical log growth/rotation and capture retries do not change this room.
    # Keep their audit facts outside the source bytes used by paid identity;
    # semantic gaps and stability still travel with every immutable snapshot.
    source_header_coverage = {
        name: {key: value for key, value in section.items()
               if key not in {"generations", "capture_attempts", "matched_rows"}}
        if isinstance(section, dict) else section
        for name, section in source_coverage.items()
    }
    header = {"chat_id": chat_id, "label": label, "rows": len(unique), "coverage": source_header_coverage}
    from ouroboros.tools.plan_evidence import json_record

    text = "\n".join(map(json_record, [header, *unique])) + "\n"
    encoded = text.encode()
    decoded = {"rows": [json.loads(line) for line in text.split("\n")[1:-1]]} if with_rows else {}
    return {**header, "coverage": source_coverage, "captured_at": utc_now_iso(), **decoded, "text": text,
            "sha256": sha256(encoded).hexdigest(), "bytes": len(encoded)}


def chat_evidence_reader(drive_root: Any):
    """Sibling of the task-result resolver; never an arbitrary file reader."""
    def read(chat: str):
        try:
            return read_room_source(drive_root, int(chat))
        except (TypeError, ValueError):
            return None
    return read


def task_room_record(drive_root: Any, task_id: str, *, gaps: set | None = None) -> dict:
    """An absent record has no links. An unreadable record leaves the plan's pointers incomplete."""
    from ouroboros.task_store import read_document

    try:
        row = read_document(drive_root, task_id)
        if row is None:
            return {}
        if not isinstance(row, dict):
            raise ValueError("Invalid task room record")
        if str(row.get("task_id") or "") != task_id:
            raise ValueError("Task identity unavailable")
        return row
    except (StoreError, OSError, sqlite3.Error, ValueError, TypeError, RecursionError):
        if gaps is None:
            raise
        gaps.add("task_record")
        return {}


class WorkRoom(NamedTuple):
    """The dialogue address and the Project proved for the work (0 outside Projects, None on failure).
    A plan lends its Project's checked history to the two live readers for the duration of the capture."""
    chat: int | None
    project: int | None
    history: EvidenceRooms | None = None


def own_room_chat(ctx: Any, drive_root: Any, *, strict: bool = False) -> int | None:
    return work_room(ctx, drive_root, strict=strict).chat


def work_room(ctx: Any, drive_root: Any, *, strict: bool = False) -> WorkRoom:
    """Resolve a live focus without borrowing history's stamps. Writers require current authority."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    rooms = RoomResolver(drive_root, strict=strict)
    meta = getattr(ctx, "task_metadata", {}) or {}
    bound = rooms(task_id, meta.get("parent_task_id"), meta.get("root_task_id"), history=False)
    if bound:
        return WorkRoom(bound, bound)
    task = {**rooms.lineage(task_id), **meta}
    for value in (getattr(ctx, "current_chat_id", None), task.get("chat_id")):
        if value is not None and value != "":
            return WorkRoom(int(value), 0)
    for field in ("parent_task_id", "root_task_id"):
        ancestor = str(task.get(field) or "")
        if ancestor:
            source = rooms.lineage(ancestor)
            if source.get("chat_id") is not None:
                return WorkRoom(int(source["chat_id"]), 0)
    return WorkRoom(None, 0)
