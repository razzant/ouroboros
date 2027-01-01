"""Read the admitted work's source dialogue and scoped material for one plugin invocation.

The caller owns grant, recipient and lifecycle checks before exposing this view. This
module accepts only host task facts, never plugin-provided row addresses, paths or rooms.
Older dialogue is reachable through an indexed, backward cursor or a recorded exact
Reply/decision link; neither a copy of the full context nor a new history store is needed.
"""
from __future__ import annotations

import io
import json
import mimetypes
import re
from bisect import bisect_left
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path, PurePosixPath
from uuid import uuid4

from ouroboros import dialogue_recall, dialogue_store
from ouroboros.answer_facts import (
    ANSWER_ACCEPTED_AT, OWNER_FORWARD, OWNER_PRESS, host_written_card, is_card_input_row, living_card_input, option_answer,
    press_record, pressed_option_record, quoted_part, row_source, submitted_fields_line,
)
from ouroboros.chat_chain import pending_imports, resolve_row, room_keys, row_address, source_row_id
from ouroboros.chat_references import (
    _author, _legacy_progress_text, excerpt_source_text, project_answer_text, published_question, question_key,
    reply_identity, reply_role, reply_target, resolve_history_row, saved_decisions, telegram_chat_row, visible_source_reply,
)
from ouroboros.chat_uploads import answer_evidence
from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
from ouroboros.dialogue_provenance import presence_metadata_binding, row_provenance
from ouroboros.owner_relay import KIND_RELAY, input_text, owner_row_source, owner_text, quotable_owner_row
from ouroboros.owner_source import recognized_speech, speech_label
from ouroboros.project_dialogue import owner_message_entry, owner_message_ref_is_valid
from ouroboros.quiz_input_facts import (
    bound_late_answer, is_late_answer_row, late_answer_message_id, late_answer_owner_text, late_answer_ref, proven_publication,
)
from ouroboros.room_membership import binding_origin_allowed
from ouroboros.secret_masking import configured_secret_values, redact_known_values
from ouroboros.store import StoreError, acquisition_budget
from ouroboros.task_results import validate_task_id
from ouroboros.tool_access_paths import optional_canonical_data_root

# These bound physical reads/payloads, not the history or the semantic horizon of the reader.
_PAGE_ROWS = 24
_PAGE_BYTES = 192 * 1024
_INLINE_CHARS = 1_024
_OPENING_CHARS = 8_192
_SLICE_CHARS = 24_576
_FILE_BYTES = 8 * 1024 * 1024
_MAIL_BYTES = 256 * 1024
_READS = frozenset({"conversation", "decisions", "attachments", "memory"})
_READ_ERRORS = (OSError, StoreError, ValueError)
_CARD_TYPES = frozenset({"card", "quiz", "quiz_answer", "quiz_closed"})
_DECISION_AUTHOR = "Ouroboros (question) / Owner (answer)"


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def _chat(row) -> int | None:
    value = row.get("chat_id", 1)
    if value is None:  # canonical legacy chat-less Main rows
        return 1
    if type(value) is int:
        return value
    return int(value) if isinstance(value, str) and value.isdecimal() else None


def _their_words(root: Path, row: dict) -> bool:
    """The owner's row of their own words; what they forwarded is signed by its row's author label."""
    return quotable_owner_row(row, root) and row_source(row, "") != OWNER_FORWARD


def _shareable(row: dict, room: int = 0) -> bool:
    # The hidden partition is no room: the reader's ``room`` judges a message or step kept there, never a card.
    chat = room if _chat(row) == HIDDEN_CHAT_ID and not _is_decision(row) else _chat(row)
    return bool(chat is not None and chat > 0 and binding_origin_allowed(chat, row)
                and not host_written_card(row.get("quiz")) and not row.get("secret_request"))


def _main_project_reply(row: dict) -> str:
    """An exact Reply can quote the authored answer inside this Main lifecycle row, not the host notice."""
    from ouroboros.presence_owner_contact import private_main_row

    if (_chat(row) == 1 and row.get("direction") in {"system", "out"} and _text(row.get("completion_answer"))
            and row_provenance(row) != "place" and not private_main_row(row)):
        return project_answer_text(row)
    return ""


def _is_decision(row: dict) -> bool:
    return row.get("type") in _CARD_TYPES or bool(row.get("card_press")) or is_late_answer_row(row)


def _press_key(row: dict) -> tuple:
    press = _mapping(row.get("card_press"))
    return ("card", *(_text(press.get(key)) for key in ("task_id", "card_id", "request_id")))


def _recorded_answer(row: dict) -> tuple[dict, str]:
    if row.get("type") == "quiz_answer" and row.get("source") == "owner_quiz_answer":
        return _mapping(row.get("quiz")), _text(row.get("task_id"))
    if ref := bound_late_answer(row):
        return ref["answer_snapshot"]["quiz"], ref["task_id"]
    return {}, ""


def _file_only_late_answer(row: dict, root: Path) -> tuple[dict, str]:
    # Named ingress records the answer snapshot and the same file refs on its
    # owner row. The placeholder has no authored words for bound_late_answer.
    ref = late_answer_ref(row.get("late_answer")) or {}
    quiz = ref.get("answer_snapshot", {}).get("quiz", {})
    if (not quiz or quiz.get("secret_outcome") or late_answer_owner_text(quiz)
            or row.get("client_message_id") != late_answer_message_id(ref["task_id"], ref["quiz_id"])
            or proven_publication(quiz) != _chat(row) or not quotable_owner_row(row, root)):
        return {}, ""
    files = answer_evidence(quiz.get("attachments"))
    return (quiz, ref["task_id"]) if files and files == answer_evidence(row.get("attachments")) else ({}, "")


def _entered_words(living: dict) -> str:
    """A living card's press: only the fields it records as independently entered are the owner's words."""
    return _text(living.get("content")) if living.get("source") == "owner_mailbox" else ""


def _opening_words(row: dict, living: dict) -> str:
    # A displayed option label belongs to the asking card, not to the owner. Only a
    # separately admitted decision can expose it, alongside the exact question and terms.
    # A late press's bubble is the card's label and proposed values, not the owner's words either.
    if row.get("card_press"):
        return _entered_words(living)
    if _is_decision(row):
        return _text(_recorded_answer(row)[0].get("comment"))
    return input_text(row)


def _dialogue_text(row: dict, root: Path) -> str:
    """Only authored chat words of a visible row. Card terms, outcomes and displayed labels use the decisions scope."""
    revised = recognized_speech(row) == "call_transcript_revision"
    if not revised and (_is_decision(row) or is_card_input_row(row)
            or any(row.get(key) for key in ("is_progress", "relay", "text_placeholder", "host_fact"))):
        return ""
    if revised or row.get("direction") == "in" and quotable_owner_row(row, root):
        return owner_text(row)
    mine = row.get("direction") == "out" and row.get("role") != "system" and not row.get("system_type")
    return excerpt_source_text(row) if mine and row.get("type") not in {"task_summary", "relay_entry", "presence_delivery"} else ""


def _opening(root: Path, ref: dict) -> dialogue_store.Row | None:
    # A checksum-only legacy reference can walk a complete room, yet cannot prove a physical opening.
    if not (owner_message_ref_is_valid(ref) and ref.get("row_sha256") and ref.get("ts")):
        return None
    entry = owner_message_entry(root, ref, require_imported=False)
    return entry if entry and _shareable(entry.row) and quotable_owner_row(entry.row, root) else None


def _question_terms(row: dict) -> tuple[str, list[str], list[str]]:
    card = _mapping(row.get("quiz"))
    options = card.get("options") if isinstance(card.get("options"), list) else []
    legacy_details = card.get("option_details") if isinstance(card.get("option_details"), list) else []
    labels, details = [], []
    terms = [_text(card.get("question")) or _text(row.get("text"))]
    for index, option in enumerate(options):
        if isinstance(option, dict):  # send_quiz publishes the terms beside each label
            label, detail = _text(option.get("label")), _text(option.get("detail"))
        else:
            label = _text(option)
            detail = _text(legacy_details[index]) if index < len(legacy_details) else ""
        labels.append(label)
        details.append(detail)
        terms.append(f"{index + 1}. {label}" + (f" ({detail})" if detail else ""))
    if stake := _text(card.get("stake")):
        terms.append("Stake: " + stake)
    if assumption := _text(card.get("assumption")):
        terms.append("If unanswered: " + assumption)
    return "\n".join(terms), labels, details


def _admitted_room(root, ctx, task, metadata) -> tuple[str, dict]:
    from ouroboros.project_facts import explicit_project_id_ok
    from ouroboros.projects_registry import PROJECT_ACTIVE, get_reserved_project

    project = _text(getattr(ctx, "project_id", "") or task.get("project_id") or metadata.get("project_id"))
    chat = getattr(ctx, "current_chat_id", None)
    chat = _chat(task) if chat is None else chat
    if project:
        if not explicit_project_id_ok(project):
            raise ValueError("unbound")
        record = get_reserved_project(root, project, strict=True)
        if not record or record.get("lifecycle") != PROJECT_ACTIVE or record.get("chat_id") != chat:
            raise ValueError("unbound")
        return project, {"kind": "project", "name": _text(record.get("name")) or "Project"}
    return "", {"kind": "main" if chat == 1 else "chat", "name": "Main" if chat == 1 else "Chat"}


@dataclass
class _WorkSources:
    root: Path
    ctx: object
    task_id: str
    project_id: str
    reads: frozenset[str]
    mask: Callable[[str], str]
    room: dict
    request: dict = field(default_factory=dict)
    source_room: int = 0
    opening_chat: int = 0
    opening_seq: int = 0
    upper: int = 0
    progress_upper: int = 0
    _sources: dict = field(default_factory=dict)
    _keys: dict = field(default_factory=dict)
    _signed: dict = field(default_factory=dict)  # ref -> author of its first issue, repeated by every later preview
    _gaps: list = field(default_factory=list)
    _decisions: dict = field(default_factory=dict)
    _after_seq: dict[str, int] = field(default_factory=dict)
    _ordered: tuple[int, ...] = ()
    _correction_rooms: dict[str, int] = field(default_factory=dict)
    _visibility: dict = field(default_factory=dict)
    _page_candidates: tuple | None = None

    def _add(self, key, load) -> str:
        if key not in self._keys:
            ref = "work" if key == "work" else uuid4().hex
            self._sources[ref] = cache(load)
            self._keys[key] = ref
        return self._keys[key]

    def _source(self, kind: str, text: str, *, author: str = "", ts: str = "", refs=(), **fields) -> dict:
        return {"kind": kind, "text": self.mask(text), "author": self.mask(author), "ts": ts, "refs": list(refs), **fields}

    def _gap(self, kind, code, ref=None):
        item = {"kind": kind, "code": code, **({"ref": ref} if ref else {})}
        if item not in self._gaps:
            self._gaps.append(item)

    def read_source(self, ref: str, *, start: int = 0, limit: int | None = None) -> dict:
        if not isinstance(ref, str) or ref not in self._sources:
            raise ValueError("not_found")
        if type(start) is not int or start < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
            raise ValueError("failed")
        try:
            with acquisition_budget(1):
                value = self._sources[ref]()
        except ValueError as exc:
            if exc.args and exc.args[0] in {"not_found", "not_permitted", "too_large", "failed"}:
                raise ValueError(exc.args[0]) from None
            raise ValueError("failed") from None
        except (OSError, StoreError):
            raise ValueError("failed") from None
        text = value["text"]
        if start > len(text):
            raise ValueError("failed")
        end = min(start + min(limit or _SLICE_CHARS, _SLICE_CHARS), len(text))
        return {**deepcopy(value), "ref": ref, "text": text[start:end],
                "complete": end == len(text), "next": end if end < len(text) else None}

    def _visible(self, row: dict, chat: int) -> bool:
        if not chat or not _shareable(row, chat):
            return False
        if chat == _chat(row) == 1 and not any(row.get(key) for key in ("task_id", "root_task_id", "parent_task_id")):
            return True
        return bool(visible_source_reply(self.root, None, chat, row=row, visibility=self._visibility))

    def _resolve_link(self, reply: dict) -> tuple[dict, int, bool] | None:
        # A whole Reply saved while history was unreadable keeps only its address; a passage is never saved that way.
        address = _text(reply.get("address"))
        if not address.startswith("row:") or (reply.get("unresolved") and reply.get("excerpt")):
            return None
        row, facts = resolve_history_row(self.root, address)
        digest = _text(reply.get("row_sha256"))
        if not row or (digest and not source_row_id(row).startswith(digest)):
            return None
        seq = facts["seq"]
        in_chat = facts["source"] == "chat"
        return (row, seq, in_chat) if seq < (self.upper if in_chat else self.progress_upper) else None

    def _reply_room(self, message: dict, target: dict, *, main_answer: bool = False) -> int | None:
        # Only an independently admitted correction may borrow its current Project's
        # visibility for this exact hop. A target's own Reply earns no such scope.
        if main_answer:
            return 1 if self.source_room == 1 else None
        if self.source_room and self._visible(target, self.source_room):
            return self.source_room
        room = self._correction_rooms.get(source_row_id(message)) if self._correction_rooms else None
        return room if room is not None and self._visible(target, room) else None

    def _reply(self, message: dict, owner: str | None = None) -> tuple[dict | None, str | None]:
        """The exact target of a Reply and its recorded selection; ``owner``: the later message's ref its gaps name."""
        ref = _mapping(message.get("reply_to"))
        if not ref.get("address"):
            return None, None
        if not self.reads.intersection({"conversation", "decisions"}):
            self._gap("reply", "not_permitted", owner)
            return None, None
        try:
            room = None
            if (resolved := self._resolve_link(ref)) is not None:
                row, seq, in_chat = resolved
                main_answer = _main_project_reply(row) if in_chat else ""
                room = self._reply_room(message, row, main_answer=bool(main_answer))
            if room is not None:
                if _is_decision(row):
                    if "decisions" not in self.reads:
                        self._gap("decisions", "not_permitted", owner)
                        return None, None
                    if row.get("type") == "card":
                        return self._living_reply(message, row, owner, seq if in_chat else None), None
                    if decision := self._decision_for(row, seq, room=room, in_chat=in_chat):
                        return self._decision_reply(decision), None
                    if question_key(row) and row.get("direction") == "out":
                        return self._question_reply(row, _question_terms(row)[0], seq if in_chat else None), None
                elif "conversation" in self.reads:
                    if in_chat and (text := main_answer or _dialogue_text(row, self.root)):
                        return (self._row(row, text, seq, chars=_OPENING_CHARS, author="Ouroboros" if main_answer else ""),
                                self._reply_excerpt(ref, row))
                    # A public step is the model's recorded speech: no host line, checkpoint or display-only reasoning.
                    step = (not in_chat and row.get("type") in {None, "", "send_message"} and not row.get("reasoning")
                            and row.get("narration") is not False and reply_role(row, progress=True) == "assistant")
                    text = (_legacy_progress_text(row) or excerpt_source_text(row)) if step else ""
                    if text.removeprefix("💬").replace("\u200b", "").strip() and (author := reply_target(
                            self.root, {"address": ref["address"], "row_sha256": source_row_id(row)})["author"]):
                        return self._row(row, text, chars=_OPENING_CHARS, author=author), None
                else:
                    self._gap("reply", "not_permitted", owner)
                    return None, None
        except _READ_ERRORS:
            pass
        self._gap("reply", "not_found", owner)
        return None, None

    def _reply_excerpt(self, reply: dict, target: dict) -> str | None:
        # Ingress attests the authored target; offsets count the rendered text,
        # not the Markdown in that row. Keep the recorded selection beside it.
        if "excerpt" in reply and reply.get("row_sha256") == source_row_id(target):
            try:
                selection = reply_identity({"reply_to": reply["address"], "reply_excerpt": reply["excerpt"]})
            except ValueError:
                return None
            return self.mask(selection["excerpt"]["text"])
        return None

    def _living_reply(self, message: dict, row: dict, owner: str | None, seq: int | None) -> dict | None:
        card_id = _text(_mapping(row.get("card")).get("card_id"))
        if row.get("direction") == "out" and card_id:
            if press := _mapping(message.get("card_press")):
                # A card's publication outlives its revisions (and may name its old author).
                # Keep the exact press's frozen decision, never the earlier transport fallback.
                if press.get("card_id") == card_id and (decision := self._decisions.get(_press_key(message))):
                    return self._decision_reply(decision)
            elif text := _text(row.get("text")):
                return self._question_reply(row, text, seq)
        self._gap("decisions", "not_found", owner)
        return None

    @staticmethod
    def _decision_reply(decision: dict) -> dict:
        return {"ref": decision["ref"], "author": _DECISION_AUTHOR, "ts": decision["ts"],
                "text": decision["question"], "truncated": decision["truncated"]}

    def _question_reply(self, row: dict, text: str, seq: int | None) -> dict:
        text = self.mask(text)
        author, ts = _author(self.root, row, seq), _text(row.get("ts"))
        ref = self._add(("question", source_row_id(row)), lambda: self._source("question", text, author=author, ts=ts))
        author = self._signed.setdefault(ref, author)
        return {"ref": ref, "text": text[:_OPENING_CHARS], "author": self.mask(author), "ts": ts,
                "truncated": len(text) > _OPENING_CHARS}

    def _row(self, row: dict, text: str, seq: int | None = None, *, chars: int = _INLINE_CHARS, author: str = "") -> dict:
        author = speech_label(row) or ("Owner" if _their_words(self.root, row) else author or _author(self.root, row, seq))
        ts = _text(row.get("ts"))
        # This is a property of the admitted row; it exposes nothing about the target.
        has_reply = bool(_text(_mapping(row.get("reply_to")).get("address")))

        def read():
            offset = len(self._gaps)
            linked, excerpt = self._reply(row, ref) if has_reply else (None, None)
            return self._source("message", text, author=author, ts=ts, refs=[linked["ref"]] if linked else [],
                                gaps=self._gaps[offset:], **({"reply_excerpt": excerpt} if excerpt is not None else {}))

        ref = self._add(("message", source_row_id(row)), read)
        author = self._signed.setdefault(ref, author)
        shown = self.mask(text)
        return {"ref": ref, "author": self.mask(author), "ts": ts, "text": shown[:chars], "truncated": len(shown) > chars,
                **({"has_reply": True} if has_reply else {})}

    def _answer_of(self, row: dict) -> tuple[dict, str]:
        block, asker = _recorded_answer(row)
        if not block and row.get("ingress_accepted") is True and row.get("text_placeholder") is True:
            block, asker = _file_only_late_answer(row, self.root)
        return block, asker

    def _decision_for(self, row: dict, seq: int, *, room: int | None = None, alternate: int | None = None,
                      living: dict | None = None, in_chat: bool = True) -> dict | None:
        if "decisions" not in self.reads:
            return None
        answered = seq if in_chat else None
        if row.get("card_press"):
            proven = row.get("direction") == "in" and quotable_owner_row(row, self.root)
            return self._card_decision(row, answered, living) if proven else None
        room = self.source_room if room is None else room
        block, asker = self._answer_of(row)
        key = question_key(row) or (asker, block.get("quiz_id"))
        if not all(isinstance(value, str) and value for value in key) or host_written_card(block):
            return None
        if key in self._decisions:
            return self._decisions[key]
        question = published_question(self.root, *key)
        if question is None or question.seq >= self.upper:
            self._gap("decisions", "not_found")
            return None
        room = next((r for r in (room, alternate) if r and self._visible(question.row, r) and self._visible(row, r)), None)
        if room is None:
            self._gap("decisions", "not_found")
            return None
        card = _mapping(question.row.get("quiz"))
        if host_written_card(card):
            return None
        if block.get("state") != "answered":
            saved = saved_decisions(self.root, [key]).get(key)
            if saved and self._visible(saved, room):
                # Read by physical identity to exclude a new answer that arrived after capture.
                exact, found = resolve_history_row(self.root, row_address(saved))
                if exact and found.get("source") == "chat" and question.seq < found["seq"] < self.upper:
                    block, answered = _recorded_answer(exact)[0], found["seq"]
        if block.get("state") != "answered" or host_written_card(block) or block.get("secret_outcome"):
            return None
        # Answer ingress binds the published room before accepting a press. A matching
        # key and visibility alone cannot supply another room's retained card copy.
        publication = proven_publication(block)
        answer_row = row.get("type") == "quiz_answer" or is_late_answer_row(row)
        if (publication is not None and _chat(question.row) != publication) or (answer_row and seq <= question.seq):
            self._gap("decisions", "not_found")
            return None
        return self._keep_decision(key, block, question.row, row, answered)

    def _keep_decision(self, key, block, question_row, answer_row, seq: int | None) -> dict:
        question, labels, details = _question_terms(question_row)
        ts = _text(block.get("answered_at")) or _text(answer_row.get("ts"))
        comment = _text(block.get("comment"))
        index = block.get("answered_index")
        if type(index) is int:
            answer = option_answer({**block, "options": labels, "option_details": details}, index, comment, model_input=True)
        elif comment.strip():
            answer = "Owner's words: " + comment
        elif answer_evidence(block.get("attachments")):
            answer = "The owner answered with an attachment and no words, without choosing an offered option."
        else:
            answer = "No words or offered option were recorded."
        answer += f" {part}" if (part := quoted_part(block)) else ""
        return self._decision(key, question, answer, ts, seq)

    def _late_position(self, seq: int | None) -> dict:
        if seq is None or not self.opening_seq < seq < self.upper:
            return {}
        slot = bisect_left(self._ordered, seq)
        field = {"after_order": slot + 1} if self._ordered[slot:slot + 1] == (seq,) else {"after_slot": slot}
        return {"after_opening": True, **field}

    def _decision(self, key, question: str, answer: str, ts: str, seq: int | None, *, addressed=False) -> dict:
        """One decision source; ``seq`` is the verified answer's position in the chat stream, when known."""
        question, answer = self.mask(question), self.mask(answer)
        # Mask the values before encoding, so redaction cannot rewrite the JSON keys or delimiters.
        ref = self._add(("decision", key), lambda: {
            **self._source("decision", "", author=_DECISION_AUTHOR, ts=ts),
            "text": json.dumps({"question": question, "answer": answer}, ensure_ascii=False),
            **(self._late_position(self._after_seq.get(ref)) or ({"after_opening": True} if addressed else {})),
        })
        after = seq is not None and self.opening_seq < seq < self.upper
        if after:
            self._after_seq[ref] = seq
        shown = {"ref": ref, "author": _DECISION_AUTHOR, "ts": ts,
                 "question": question[:_OPENING_CHARS], "answer": answer[:_OPENING_CHARS],
                 "truncated": max(len(question), len(answer)) > _OPENING_CHARS, "after_opening": after or addressed}
        self._decisions[key] = shown
        return shown

    def _living(self, row: dict) -> dict:
        """A late press's accepted submission as the card store records it; unreadable is no reading, never the bubble."""
        try:
            return living_card_input(row, self.root) if row.get("card_press") else {}
        except _READ_ERRORS:
            return {}

    def _card_decision(self, row: dict, seq: int | None, living: dict | None, *, addressed=False) -> dict | None:
        """A late press on a living card: the card's text and the press as the host recorded them, apart from any
        typed words, under the asking task, like a quiz answer. An unavailable submission supplies neither."""
        key = _press_key(row)
        if not all(key):
            return None
        if decision := self._decisions.get(key):
            if seq is not None and self.opening_seq < seq < self.upper:
                self._after_seq.setdefault(decision["ref"], seq)
            return decision
        living = self._living(row) if living is None else living
        target, asker = _mapping(living.get("reply_to")), _text(living.get("source_task_id"))
        question, label = _text(target.get("text")), _text(target.get("pressed_label"))
        if not (asker and target.get("card_id") and question.strip()):
            return None
        if living.get("source") == OWNER_PRESS:
            answer = press_record(label, asker, who="the owner", card=living)
        elif words := _entered_words(living):
            answer = pressed_option_record(label, asker, who="the owner") + "\nOwner's words: " + words
        else:  # the host's notice: whether any submitted value was typed is not recorded
            answer = _text(living.get("content"))
        answer = "\n".join(part for part in (answer, submitted_fields_line(target)) if part)
        ts = _text(living.get(ANSWER_ACCEPTED_AT)) or _text(row.get("ts"))
        return self._decision(key, question, answer, ts, seq, addressed=addressed)

    def _page_ref(self, before: int) -> str:
        def read():
            # The request deduplicates its own gaps. Each later page needs its own evidence,
            # even when a decision was missing on an earlier page too.
            from dataclasses import replace
            page = replace(self, _gaps=[])
            rows, previous, gaps = page._conversation_page(before)
            return self._source("conversation", json.dumps(rows, ensure_ascii=False),
                                refs=[row["ref"] for row in rows], previous=previous, gaps=gaps + page._gaps)
        return self._add(("conversation", before), read)

    def _conversation_probes(self) -> tuple:
        if self._page_candidates is None:
            from ouroboros.projects_registry import RoomResolver, list_reserved_projects

            if not self.source_room:
                raise ValueError("not_found")
            reserved = {row["id"]: row for row in list_reserved_projects(self.root, strict=True)}
            resolver, uncertain = RoomResolver(self.root, strict=True, reserved=reserved), set()
            # The invocation reuses this address list. A newly imported chat can be missing
            # in an unfinished segment even when a later page sees a clean ledger.
            pending = pending_imports(self.root, "chat")[1]  # Project openings can land late too
            if pending is None:  # A stopped cutover has not assigned the archive its spans yet.
                pending = ((0, self.opening_seq),)
            keys, origins, admits, _ = room_keys(self.root, self.source_room, strict=True, resolver=resolver,
                                                 upper=self.opening_seq, gaps=uncertain)
            self._page_candidates = keys, tuple(origins), admits, uncertain, pending
        return self._page_candidates

    def _conversation_page(self, before: int) -> tuple[list, str | None, list]:
        keys, seqs, admits, uncertain, pending = self._conversation_probes()
        batch = dialogue_store.probe_rows(self.root, "chat", keys, before=before, limit=_PAGE_ROWS,
                                          max_bytes=_PAGE_BYTES, existing_only=True, seqs=seqs)
        lower = batch[-1].seq if batch else 0
        coverage = dialogue_store.range_coverage(self.root, "chat", lower=lower, upper=before)
        shown = [(e.seq, e.row) for e in reversed(batch) if _shareable(e.row, self.source_room) and admits(e.row)]
        try:  # One lineage read names the page's rows as memory does; unread, each keeps what its own fields say.
            named, notes = dialogue_recall.label_authors(self.root, shown)
        except Exception:
            named, notes = {}, ()
        rows, named = [], named if set(notes) <= {dialogue_recall.OWNER_ACCOUNTS_UNREAD} else {}
        for seq, row in shown:
            if _is_decision(row):
                # A question alone is not an owner's decision. On an answer look up its terms even
                # when they are much older than the page. The self-ref identifies this answer preview
                # to readers that have not seen the decision in the opening request.
                if row.get("type") not in {"quiz", "card"} and (decision := self._decision_for(row, seq)):
                    rows.append({**self._decision_reply(decision), "text": decision["answer"][:_INLINE_CHARS],
                                 "truncated": True, "refs": [decision["ref"]]})
            elif text := _dialogue_text(row, self.root):
                rows.append(self._row(row, text, author=named[seq]["label"] if seq in named else ""))
        previous = self._page_ref(lower) if batch and dialogue_store.has_probe_rows(
            self.root, "chat", keys, lower=0, before=lower, seqs=seqs) else None
        # A page without a predecessor also answers for the prefix it did not return.
        start = lower if previous else 0
        incomplete = bool(uncertain or not coverage["imported"] or coverage["gaps"]
                          or any(base < before and start < stop for base, stop in pending))
        if previous is None and lower and not incomplete:
            oldest = dialogue_store.range_coverage(self.root, "chat", upper=lower)
            incomplete = not oldest["imported"] or bool(oldest["gaps"])
        return rows, previous, ([{"kind": "conversation", "code": "history_incomplete"}] if incomplete else [])

    def _attachments(self, authority, roots):
        from ouroboros.artifacts import resolve_attachment_manifest

        if not (authority.get("attachment_manifest") or authority.get("attachment_manifest_ref")):
            return []
        for drive in roots:
            try:
                manifest = resolve_attachment_manifest(drive, self.task_id, authority)
                break
            except (OSError, ValueError, TypeError):
                continue
        else:
            self._gap("attachments", "not_found")
            return []
        return self._attachment_refs(manifest, roots)

    def _attachment_refs(self, rows, roots, *, after=None):
        files = []
        for row in rows:
            mime, name = _text(row.get("mime")), _text(row.get("label")) or "attachment"
            if mime in {"", "application/octet-stream"}:
                mime = mimetypes.guess_type(name, strict=False)[0] or mime
            ref = None
            if "attachments" in self.reads:
                if row.get("status") != "staged":
                    self._gap("attachments", "not_found")
                elif _text_attachment(row, mime):
                    key = ("attachment", after, _text(row.get("relpath")), _text(row.get("sha256")), row.get("size"))
                    ref = self._add(key, lambda row=row, key=key: self._attachment_page(self._keys[key], roots, row))
                else:
                    self._gap("attachments", "text_unavailable")
            files.append({"ref": ref, "name": self.mask(name), "mime": mime, "size": row.get("size")})
        return files

    def _attachment_page(self, ref: str, roots, row) -> dict:
        text = _attachment_text(self.ctx, roots, self.task_id, row)
        if text is None:  # its verified bytes hold no text: an empty page beside a named gap, not a failed read
            return self._source("attachment", "", gaps=[{"kind": "attachments", "code": "text_unavailable", "ref": ref}])
        return self._source("attachment", text)

    def _keep_correction(self, row, seq, seen, corrections) -> bool:
        if not self.opening_seq < seq < self.upper:
            return False
        digest = source_row_id(row)
        if digest in seen:
            return True
        source = self._visible(row, self.source_room)
        target = getattr(self.ctx, "current_chat_id", None) if self.project_id else None
        in_target = target and target != self.source_room and self._visible(row, target)
        if not (source or in_target):
            self._gap("corrections", "not_permitted")
            return False
        seen.add(digest)
        if _is_decision(row):  # an answer after the opening is read only as a decision
            if "decisions" not in self.reads and "conversation" in self.reads:
                self._gap("decisions", "not_permitted")
            elif "decisions" in self.reads and not self._decision_for(row, seq, room=self.source_room if source else target,
                                                                     alternate=target if source and in_target else None):
                self._gap("decisions", "not_found")
        elif "conversation" in self.reads and row.get("direction") == "in" and (text := _dialogue_text(row, self.root)):
            if in_target and _mapping(row.get("reply_to")).get("address"):
                self._correction_rooms[digest] = target
            entry = self._linked(row, text)
            self._after_seq[entry["ref"]] = seq
            corrections.append((seq, entry))
        return True

    def _linked(self, row: dict, text: str) -> dict:
        """A later owner message with the exact Reply and selection it carries, linked as the opening's are."""
        entry = self._row(row, text)
        linked, excerpt = self._reply(row, entry["ref"])
        return {**entry, "reply_to": linked["ref"] if linked else None, "reply_excerpt": excerpt}

    def _carried(self, item: dict, exact: bool) -> tuple | None:
        """The row a carried corpus entry names: by its full address, else a quiz answer held without its row by its
        question and asker. A named question and asker must be the recorded act's own; its words are never read."""
        key = (_text(item.get("source_task_id")), _text(item.get("quiz_id")))
        if exact:
            chat = _chat(item) if item.get("chat_id") is not None else self.opening_chat
            address = f"row:{chat}@{_text(item.get('ts'))}#{_text(item.get('row_sha256'))}"
            row, facts = resolve_row(self.root, address) if chat else (None, {})
        elif all(key) and (saved := saved_decisions(self.root, [key]).get(key)):
            row, facts = resolve_history_row(self.root, row_address(saved))
            row = row if facts.get("source") == "chat" else None
        else:
            return None
        if row and all(key):
            block, asker = self._answer_of(row)
            row = row if (asker, _text(block.get("quiz_id"))) == key else None
        return (row, facts["seq"]) if row else None

    def _corrections(self, metadata: dict, roots) -> tuple[list, list]:
        """One bounded drain of later owner acts and their files; no ack, rendered fallback or history replay."""
        from ouroboros.owner_mailbox import KIND_CARD_INPUT, KIND_OWNER_TEXT, _mailbox_path, drain_owner_entries
        from ouroboros.safety_evidence import trusted_mail_kind

        corrections, files, legacy, seen = [], [], [], set()
        context = bool(self.reads.intersection({"conversation", "decisions"}))
        for item in (metadata.get("owner_corpus") or ()) if context else ():
            item = _mapping(item)
            # A press or answer the starting run held (start_task carries them by value) binds to its recorded act.
            answer = is_card_input_row(item)
            exact = bool(re.fullmatch(r"[0-9a-f]{64}", _text(item.get("row_sha256"))) and _text(item.get("ts")))
            if not (answer or exact and (item.get("source") in ("direct_incoming", OWNER_FORWARD)
                    or trusted_mail_kind(item.get("mail_kind"), source=item.get("source")) == KIND_OWNER_TEXT)):
                continue
            try:
                if found := self._carried(item, exact):
                    self._keep_correction(*found, seen, corrections)
                    continue
            except _READ_ERRORS:
                pass
            # Corpus text without the exact input is not proof. A direct card delivery is checked in its own mail.
            self._gap("decisions" if answer else "corrections",
                      "not_permitted" if answer and "decisions" not in self.reads else "not_found")
        mail_ids = set()
        for drive in roots:
            path = _mailbox_path(drive, self.task_id)
            try:
                if path.stat().st_size > _MAIL_BYTES:
                    self._gap("corrections", "too_large")
                    continue
            except FileNotFoundError:
                continue
            status = {}
            for entry in drain_owner_entries(drive, self.task_id, include_acknowledged=True, seen_ids=mail_ids,
                                             kinds={KIND_OWNER_TEXT, KIND_RELAY, KIND_CARD_INPUT}, _read_status=status):
                try:
                    self._keep_mail(entry, drive, seen, corrections, files, legacy, context)
                except _READ_ERRORS:
                    self._gap("corrections", "not_found")
            if not status.get("complete"):
                self._gap("corrections", "not_found")
        # Both carriers can resolve to the same chat stream. Mail without a resolved
        # row keeps its own order; it has no comparable position in that stream.
        return [entry for _, entry in sorted(corrections, key=lambda item: item[0])] + legacy, files

    def _keep_mail(self, entry, drive, seen, corrections, files, legacy, context):
        from ouroboros.owner_mailbox import (
            KIND_CARD_INPUT, addressed_attachment_rows, addressed_attachment_source,
            addressed_card_press, addressed_work_reply_source,
        )

        kind = entry["kind"]
        if (entry.get("recorded_kind", kind) != kind or entry.get("host_carried") is not None
                or entry.get("origin_suppressed") or entry.get("quiz_delivery")):
            return
        if kind == KIND_CARD_INPUT:
            if "decisions" in self.reads:
                if not self._card_decision(entry, None, addressed_card_press(self.root, entry), addressed=True):
                    self._gap("decisions", "not_found")
            elif context:
                self._gap("decisions", "not_permitted")
            return
        relay = kind == KIND_RELAY
        if (relay and entry.get("work_reply") is not True) or (not relay and (entry.get("relay") or entry.get("card_delivery"))):
            return
        held = entry.get("owner_rows")
        has_files = "attachments" in self.reads and ("attachment_manifest_ref" in entry or entry.get("attachment_manifest")
                    or relay and isinstance(held, list) and any(_mapping(row).get("attachments") for row in held))
        if not context and not has_files:
            return
        file_ref = addressed_attachment_source(self.root, self.task_id, entry) if has_files else None
        ref = file_ref or (addressed_work_reply_source(self.root, self.task_id, entry) if relay else entry.get("origin_message_ref"))
        if not ref and not relay and (copy := _mapping(entry.get("source_row"))) and _shareable(copy):
            ref, _ = owner_row_source(copy)
        if ref and (found := _opening(self.root, _mapping(ref))):
            row = found.row
            if (entry.get("late_answer") and not is_late_answer_row(row)
                    or entry.get("card_press") and _press_key(entry) != _press_key(row)):
                self._gap("decisions", "not_found")
                return
            if self._keep_correction(row, found.seq, seen, corrections) and has_files:
                try:
                    manifest = list(addressed_attachment_rows(drive, self.task_id, entry, row)) if file_ref else []
                    if not manifest or relay and len(manifest) < len(row.get("attachments") or ()):
                        self._gap("attachments", "not_found")
                    roots = tuple(dict.fromkeys((drive, self.root)))
                    files.extend((found.seq, item) for item in self._attachment_refs(manifest, roots, after=found.seq))
                except _READ_ERRORS + (TypeError,):
                    self._gap("attachments", "not_found")
            return
        named = (ref or relay or any(key in entry for key in ("late_answer", "card_press", "origin_message_ref", "source_row",
                                                               "attachment_manifest", "attachment_manifest_ref", "_attachment_route")))
        if named:
            self._gap("attachments" if has_files else "decisions" if entry.get("card_press") else "corrections", "not_found")
        elif (self.source_room and "conversation" in self.reads and _text(entry.get("msg_id")) and (text := _text(entry.get("text")))):
            # An older, typed plain letter has no source pointer or host file/card render.
            legacy.append(self._linked({**entry, "direction": "in", "chat_id": self.source_room,
                                        "reply_to": entry.get("reply_reference")}, text))

    def _memory_page(self, after: str = "") -> tuple[list, str | None, list]:
        from ouroboros.knowledge import inventory_knowledge, resolve_knowledge_address

        root_shelf = resolve_knowledge_address(self.root, "overview", f"project:{self.project_id}")
        if not root_shelf.shelf.resolve().is_relative_to(self.root / "projects" / self.project_id):
            raise ValueError("not_permitted")
        notes = inventory_knowledge(root_shelf, navigation=True, after=after, limit=_PAGE_ROWS + 1, strict=True)
        next_ref = None
        if len(notes) > _PAGE_ROWS:
            notes = notes[:_PAGE_ROWS]
            cursor = notes[-1]["topic"]

            def read():
                rows, more, gaps = self._memory_page(cursor)
                return self._source("memory_index", json.dumps(rows, ensure_ascii=False),
                                    refs=[row[key] for row in rows for key in ("ref", "summary_ref") if key in row],
                                    more=more, gaps=gaps)

            next_ref = self._add(("memory_index", cursor), read)
        found, gaps = [], []
        for row in notes:
            if row.get("state") != "active":
                continue
            topic = row["topic"]
            try:
                address = resolve_knowledge_address(self.root, topic, root_shelf.scope)
                stamp = address.path.stat()
            except _READ_ERRORS:  # one note that vanished or cannot be read after listing; the others stay
                gaps[:] = [{"kind": "memory", "code": "not_found"}]
                continue
            ref = self._add(("memory", topic), lambda a=address, s=stamp: self._source("memory", _note_text(a, s)))
            raw = _text(row.get("summary"))
            summary, title = self.mask(raw), self.mask(_text(row.get("title")) or topic)
            preview = {"ref": ref, "title": title, "summary": summary[:_INLINE_CHARS],
                       "truncated": len(summary) > _INLINE_CHARS}
            if preview["truncated"]:
                preview["summary_ref"] = self._add(("memory_summary", topic),
                                                   lambda value=raw: self._source("memory_summary", value))
            found.append(preview)
        return found, next_ref, gaps

    def populate(self, task, metadata, origin, authority):
        text, ts, reply, excerpt, decision = "", "", None, None, None
        rows, next_ref = [], None
        if origin is None:
            self._gap("origin", "not_found")
        else:
            row = origin.row
            self.opening_chat = self.source_room = _chat(row)
            self.opening_seq = origin.seq
            if telegram_chat_row(row.get("source"), self.source_room, row.get("client_message_id")):
                # The physical Telegram address is not a Project's room number. Ingress decides the
                # logical Project once and records it on a directed Reply; ordinary bridge ingress is Main.
                decided = _mapping(row.get("reply_to")).get("telegram_room_chat_id", 0)
                self.source_room = (decided or 1) if type(decided) is int and decided >= 0 else 0
                if not self.project_id and self.source_room == 1:
                    self.room = {"kind": "main", "name": "Main"}
            living = self._living(row)
            text, ts = _opening_words(row, living), _text(row.get("ts"))
            if _is_decision(row):
                if "decisions" not in self.reads:
                    self._gap("decisions", "not_permitted")
                else:
                    try:
                        if not (decision := self._decision_for(row, origin.seq, living=living)):
                            self._gap("decisions", "not_found")
                    except _READ_ERRORS:
                        self._gap("decisions", "not_found")
            reply, excerpt = self._reply(row)
            if decision and not reply and not row.get("reply_to"):
                reply = self._decision_reply(decision)
            if "conversation" in self.reads:
                try:
                    rows, next_ref, gaps = self._conversation_page(origin.seq)
                    self._gaps.extend(item for item in gaps if item not in self._gaps)
                except _READ_ERRORS:
                    self._gap("conversation", "not_found")
                if reply:
                    # Enrich a message in its stored position; a decision already
                    # has its answer preview. A linked source need not be in the page.
                    for i, entry in enumerate(rows):
                        if entry["ref"] == reply["ref"]:
                            if "refs" not in entry:
                                rows[i] = reply
                            break
                    else:
                        rows.insert(0, {**reply, "out_of_page": True})
        corrections, later_files = [], []
        roots = tuple(dict.fromkeys([Path(self.ctx.drive_root), self.root]))
        if origin is not None and self.reads.intersection({"conversation", "decisions", "attachments"}):
            try:
                corrections, later_files = self._corrections(metadata, roots)
            except _READ_ERRORS:
                self._gap("corrections", "not_found")
        files = self._attachments(authority, roots)
        qualified = self.mask(text)
        work = {"text": qualified[:_OPENING_CHARS], "ts": ts, "truncated": len(qualified) > _OPENING_CHARS,
                "reply_to": reply["ref"] if reply else None, "reply_excerpt": excerpt, "attachments": files}
        if task.get("source") == "promote_chat_to_task" and (objective := _text(task.get("objective"))):
            shown = self.mask(objective)
            work.update(objective=shown[:_OPENING_CHARS], objective_truncated=len(shown) > _OPENING_CHARS,
                        objective_available=True)
            if work["objective_truncated"]:
                work["objective_ref"] = self._add("objective", lambda: self._source("objective", objective, author="Ouroboros"))
        memory, memory_next = [], None
        if "memory" in self.reads and self.project_id:
            try:
                memory, memory_next, gaps = self._memory_page()
                self._gaps.extend(item for item in gaps if item not in self._gaps)
            except _READ_ERRORS:
                self._gap("memory", "not_found")
        decisions = [{**item, "opening": item is decision} for item in self._decisions.values()]
        # Order only the later acts this request actually contains. A subsequent source read cannot renumber them.
        later = [(self._after_seq[item["ref"]], item) for item in decisions + corrections if item["ref"] in self._after_seq]
        self._ordered = tuple(sorted({seq for seq, _ in later + later_files}))
        for seq, item in later + later_files:
            item["after_order"] = bisect_left(self._ordered, seq) + 1
        if later_files:
            work["later_attachments"] = [item for _, item in sorted(later_files, key=lambda pair: pair[0])]
        self.request = {"room": {**self.room, "name": self.mask(self.room["name"])}, "work": work,
                        "conversation": {"rows": rows, "next": next_ref},
                        "decisions": decisions,
                        "corrections": corrections, "memory": memory, "memory_next": memory_next, "gaps": list(self._gaps)}
        self._work_source(text, ts, origin)

    def _work_source(self, text, ts, origin):
        """A normal tool starts with 'work', without the router's discovery request."""
        work = self.request["work"]
        conversation = self._page_ref(origin.seq) if origin is not None and self.source_room and "conversation" in self.reads else None
        children = {"reply_to": work["reply_to"], "reply_excerpt": work["reply_excerpt"], "conversation": conversation,
                    "attachments": work["attachments"] if "attachments" in self.reads else [],
                    **({"later_attachments": work["later_attachments"]} if "later_attachments" in work else {}),
                    **{key: work[key] for key in ("objective", "objective_ref", "objective_truncated", "objective_available")
                       if key in work},
                    **{key: self.request[key] for key in ("decisions", "corrections", "memory", "memory_next")}}
        refs = [r for r in (children["reply_to"], conversation, children["memory_next"], work.get("objective_ref")) if r]
        refs += [entry["ref"] for key in ("attachments", "later_attachments", "decisions", "corrections", "memory")
                 for entry in children.get(key, ()) if entry["ref"]]
        refs += [entry["summary_ref"] for entry in children["memory"] if "summary_ref" in entry]
        children, gaps = deepcopy(children), deepcopy(self.request["gaps"])
        author = (speech_label(origin.row) or ("Owner" if _their_words(self.root, origin.row) else
                                               _author(self.root, origin.row, origin.seq))) if origin else ""
        self._add("work", lambda: self._source("work", text, author=author, ts=ts,
                                               refs=dict.fromkeys(refs), sources=children, gaps=gaps))


def _note_text(address, stamp) -> str:
    from ouroboros.knowledge import read_knowledge_note
    from ouroboros.utils import file_identity

    path = address.path
    if not path.resolve().is_relative_to(address.shelf.resolve()) or path.is_symlink():
        raise ValueError("not_permitted")
    if stamp.st_size > _FILE_BYTES:
        raise ValueError("too_large")
    if file_identity(path.stat()) != file_identity(stamp):
        raise ValueError("not_found")
    note = read_knowledge_note(address)
    if file_identity(path.stat()) != file_identity(stamp) or note.parse_error or note.state != "active":
        raise ValueError("not_found")
    # Frontmatter carries linked rooms and account identifiers, not note prose.
    return note.source.text_at(note.source.body_span)


def _text_attachment(row, mime) -> bool:
    return (not row.get("is_image") and (mime.startswith("text/") or mime in {"application/json", "application/xml"}
            or mime.endswith(("+json", "+xml")) or mime in {"", "application/octet-stream"}))


def _attachment_text(ctx, roots, task_id, row) -> str | None:
    """The staged file's text, or None when its verified bytes are not UTF-8 text. Other failures raise their code."""
    from ouroboros.artifact_storage import stream_artifact_file
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.protected_artifacts import block_reason_for_path

    rel = PurePosixPath(_text(row.get("relpath")))
    size, digest = row.get("size"), _text(row.get("sha256"))
    if (row.get("root") != "artifact_store" or len(rel.parts) != 2 or rel.parts[0] != "attachments"
            or rel.parts[1] in {".", ".."} or "\\" in rel.parts[1] or ":" in rel.parts[1]
            or type(size) is not int or size < 0 or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("not_permitted")
    if size > _FILE_BYTES:
        raise ValueError("too_large")
    for root in roots:
        base = task_artifact_dir_path(root, task_id)
        path = base.joinpath(*rel.parts)
        try:
            if (path.is_symlink() or not path.resolve(strict=True).is_relative_to(base.resolve(strict=True))
                    or base.resolve(strict=True) != root.resolve(strict=True) / base.relative_to(root)
                    or path.resolve(strict=True) != base.resolve(strict=True).joinpath(*rel.parts)
                    or block_reason_for_path(ctx, path, "read_bytes")):
                raise ValueError("not_permitted")
            if path.stat().st_size != size:
                continue
            sink = io.BytesIO()
            stream_artifact_file(path, sink, expected={"size": size, "sha256": digest, "immutable": True})
        except OSError:
            continue
        try:
            text = sink.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
        return None if "\x00" in text else text
    raise ValueError("not_found")


def open_work_sources(task, *, ctx, reads) -> _WorkSources:
    """One invocation-local view; ``task`` may be the admitted record or its bound ToolContext metadata.

    ``reads`` is the effective, already-confirmed reader policy. Keep this object at the
    host, even for child-process plugins. Only its request and read results cross the bridge.
    """
    root = optional_canonical_data_root(ctx)
    task = _mapping(task)
    metadata = {**_mapping(getattr(ctx, "task_metadata", None)), **_mapping(task.get("metadata"))}
    bound = getattr(ctx, "task_id", None)
    if not root or not bound or task.get("id", bound) != bound or not getattr(ctx, "task_lifecycle_bound", False):
        raise ValueError("unbound")
    if presence_metadata_binding(metadata) is not None or task.get("_presence_turn"):
        raise ValueError("not_permitted")
    tid = validate_task_id(bound)
    included = frozenset(reads or ()) & _READS
    if getattr(ctx, "task_depth", 0) or task.get("parent_task_id") or metadata.get("parent_task_id"):
        # A child can use its staged inputs; it doesn't acquire the root's whole dialogue.
        included &= {"attachments", "memory"}
    secrets = configured_secret_values()
    with acquisition_budget(1):
        try:
            project, room = _admitted_room(root, ctx, task, metadata)
        except (OSError, StoreError) as exc:
            raise ValueError("unbound") from exc
        view = _WorkSources(root, ctx, tid, project, included, lambda text: redact_known_values(text, secrets), room)
        ref = _mapping(task.get("origin_message_ref") or metadata.get("origin_message_ref"))
        origin = None
        if ref and not getattr(ctx, "task_depth", 0) and not task.get("parent_task_id") and not metadata.get("parent_task_id"):
            try:
                view.upper = dialogue_store.stream_end(root, "chat", existing_only=True)
                view.progress_upper = dialogue_store.stream_end(root, "progress", existing_only=True)
                found = _opening(root, ref)
                if found is not None and found.seq < view.upper:
                    origin = found
            except _READ_ERRORS:
                pass  # unproved opening is named; a task draft is never a replacement for it
        authority = next((item for item in (_mapping(getattr(ctx, "task_contract", None)), task)
                          if item.get("attachment_manifest") or item.get("attachment_manifest_ref")), {})
        view.populate(task, metadata, origin, authority)
        return view
