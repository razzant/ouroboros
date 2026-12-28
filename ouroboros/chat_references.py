"""Host-owned message addresses and Reply facts, shared by every owner ingress.

Web quotes and proven work addresses are separate. Telegram resolves its Project turn and
retries transient reads. Excerpts require authored words and remain sender-reported
citations; letter parts remain local context.
"""
from __future__ import annotations

import copy
import functools
import re
from collections.abc import Callable
from hashlib import sha256
from typing import Any, Dict, Mapping

from ouroboros import chat_chain
from ouroboros import peer_letter_reply as peer_reply
from ouroboros.chat_chain import format_address, parse_address, resolve_row, row_address
from ouroboros.chat_chain import resolve_history_row as resolve_history_row
from ouroboros.chat_uploads import delivery_failures, web_attachment_caption
from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
from ouroboros.store import StoreBusy, StoreError, StoreMigrating, acquisition_budget

TELEGRAM_SOURCE = "skill:telegram"  # the bundled owner bridge's authenticated ingress identity
# The host's mark on a proven Telegram address (``proven_address``), never an ingress's: a room's binding drops it
# and ``exact_reply`` (``LocalChatBridge.activate_update_transport``).
ADDRESS, REPLY_ADDRESS, ROOT_ADDRESS = "host_address", "reply", "root"

# A selected passage's source as acceptance captured it. It rides the delivery's ``reply_reference``
# by value, so a work reads it when history cannot (``owner_words.reply_target``), and is never stored on the owner row.
SOURCE_KEYS = ("text", "attachments", "source_author", peer_reply.CAPTURE)


def stored_reply(reply):
    """A Reply reference as the owner row stores it and every client reads it: without the captured source."""
    return {key: value for key, value in reply.items() if key not in SOURCE_KEYS} if isinstance(reply, dict) else reply


def has_source(reply) -> bool:
    """Whether a reference carries its selected passage's source (words or files), not only its preview."""
    return isinstance(reply, dict) and bool(peer_reply.captured(reply) if peer_reply.is_key(reply.get("address"))
                                           else reply.get("text") or reply.get("attachments"))


WORK_CARD_FIELDS = ("address", "chat_id", "role", "author_label", "kind", "snippet", "chars", "task_id")


def accepted_work_card(reference: Any) -> Dict[str, Any]:
    """The work card a Reply answers as its acceptance captured it (``resolve_reply``: address, author and preview), for
    a reader holding the Reply's reference without its chat row; no task is read and nothing is granted. {} for any
    other reference, an unresolved ``task:`` address included: it captured no card to name."""
    reference = reference if isinstance(reference, Mapping) else {}
    address = reference.get("address")
    if not (isinstance(address, str) and address.startswith("task:") and reference.get("kind") == "work_card"
            and reference.get("task_id", address[5:]) == address[5:] and reference.get("role", "assistant") == "assistant"
            and not any(reference.get(key) for key in ("unresolved", "excerpt", "program_source", "card_id"))):
        return {}
    from ouroboros.task_results import validate_task_id

    try:
        if validate_task_id(address[5:]) != address[5:]:
            return {}
    except ValueError:
        return {}
    if any(key in reference and type(reference[key]) is not (int if key in ("chat_id", "chars") else str)
           for key in WORK_CARD_FIELDS):
        return {}
    return {key: reference[key] for key in WORK_CARD_FIELDS if key in reference}


def exact_row_address(address: Any) -> bool:
    """Whether ``address`` names one chat row exactly (``row:<chat>@<ts>#<digest>``, ``chat_chain.parse_address``)."""
    try:
        parse_address(str(address or ""))
    except ValueError:
        return False
    return True


def _visible_history_row(root, address, *, strict_transient=False):
    """An exact Reply uses the history resolver and the owner-visible home of an internal progress row."""
    row, found = (resolve_history_row(root, address, strict_transient=True) if strict_transient
                  else resolve_history_row(root, address))
    if found.get("source") == "progress" and found["address"]["chat_id"] <= HIDDEN_CHAT_ID:
        facts = _strict_room(root, 1, {}, strict_transient=strict_transient)
        if not facts or history_row_destination(root, row, 1, *facts)["state"] not in {"found", "moved"}:
            return None, {}  # an internal address alone proves no owner-visible home
    return row, found


def reply_target(drive_root: Any, reference: Any, *, with_source: bool = False, visible: bool = False) -> Dict[str, Any]:
    """Read both history streams as context, never owner words. Late results keep only their locator (no source flag).
    A selected passage reads authored chat (without a position, the row a whole Reply reads) or keeps its acceptance capture.
    ``with_source`` distinguishes unreadable from available (including empty words or files alone) and carries
    ``AUTHORED_SOURCE`` when the text opens with its row's authored words. ``visible`` reads a lifecycle row's
    authored answer in place of the stored notice; the default serves the owner corpus and Safety."""
    reference = reference if isinstance(reference, Mapping) else {}
    address = str(reference.get("address") or "")
    if peer_reply.is_key(address):
        return peer_reply.target(drive_root, reference)
    if not address or address.startswith("task:"):
        return {}
    citation = {"excerpt": reference["excerpt"]} if reference.get("excerpt") else {}
    from ouroboros.dialogue_provenance import program_source, quote_words, render_row_text

    base = {"address": address, "author": "", "text": ""}
    if reference.get("unresolved"):
        return {**base, **citation, **({"source_available": False} if with_source else {})}
    try:
        placed = citation and citation["excerpt"].get("start_utf16") is not None
        wanted = address
        if not citation and (digest := reference.get("row_sha256")):
            if not isinstance(digest, str) or not digest.startswith(parse_address(address)["row_sha256"]):
                raise ValueError("Reply source digest disagrees with its address")
            wanted = address.rsplit("#", 1)[0] + "#" + digest
        row, found = (chat_chain.resolve_row if placed else _visible_history_row)(drive_root, wanted) if drive_root is not None else (None, {})
        progress = found.get("source") == "progress"
    except (StoreError, OSError, ValueError, TypeError):
        row, found, progress = None, {}, False
    kind = program_source(row) if row else reference.get("program_source")
    if kind == "late_result":
        return {**base, "program_source": kind}
    if kind:
        base["program_source"] = kind
        if row:
            base["snippet"] = _snippet(quote_words(row))
        elif reference.get("project_notice") is True:
            base["project_notice"] = True  # the stored preview is a receipt, not the program's words
        else:
            base["snippet"] = reference.get("snippet", "")
    if not row:
        held = reference.get("text")
        by_value = ({"text": held, **({"attachments": reference["attachments"]} if reference.get("attachments") else {})}
                    if citation and isinstance(held, str) and held else {})
        role = {"role": reference["role"]} if citation and reference.get("role") in REPLY_ROLES else {}
        read = {"source_available": bool(by_value), **(_captured_source(reference, held) if by_value else {})} if with_source else {}
        return {**base, "author": str(reference.get("author") or reference.get("author_label") or ""), **by_value, **citation, **role, **read}
    read = {"source_available": True} if with_source else {}
    if display := card_reply_display(drive_root, row):
        return {**base, "author": "System", "text": display, **citation, **read}
    answer = project_answer_text(row) if citation or visible else ""
    base["author"] = "Ouroboros" if answer else _author(drive_root, row, None if progress else found.get("seq"))
    if progress:
        base["row_sha256"] = found["address"]["row_sha256"]

    def proof(text):
        fact = authored_source(drive_root, row, text) if read and not progress else {}
        if fact and not citation:
            fact[AUTHORED_SOURCE]["author"] = base["author"]
        return fact

    citation = citation and {**citation, "role": reply_role(row, progress=progress)}
    if placed or citation and not progress and _quotable(drive_root, row) or delivery_failures(row.get("attachments")):
        files = excerpt_source_attachments(row)
        text = "" if row.get("text_placeholder") else excerpt_source_text(row)
        return {**base, "text": text, **citation, **({"attachments": files} if files else {}), **read, **proof(text)}
    own_reply = row.get("reply_to")
    text = answer or (_legacy_progress_text(row) if progress else "") or (
        quote_words(row) if isinstance(own_reply, Mapping) and own_reply.get("excerpt")
        else render_row_text(row, model_reply=True))
    return {**base, "text": text, **citation, **read, **proof(text)}


# An outgoing row whose author only the lineage epoch decides, where that epoch or the row's position is unread here.
LINEAGE_UNREAD_AUTHOR = "outgoing, author not established (lineage not read here)"


def _author(root: Any, row: Dict[str, Any], seq: Any) -> str:
    """``row``'s author as ``memory_read(rows=true)`` names it (``dialogue_recall.label_authors``), read in the store
    that holds it at ``seq``. An outgoing row without lineage is mine only by the lineage epoch at its position: one
    written before lineage was recorded that no task result claims reads ``outgoing, author not recorded``. Where that
    reader can only note the epoch or position unread, such a row keeps that fact (``LINEAGE_UNREAD_AUTHOR``), never
    mine by its fields."""
    from pathlib import Path

    from ouroboros.dialogue_provenance import _LINEAGE_FIELDS, row_author

    author = row_author(row)  # "ouroboros" from its fields alone is only that reader's last rule, after the epoch's
    if author["kind"] != "ouroboros" or any(str(row.get(key) or "").strip() for key in _LINEAGE_FIELDS):
        return author["label"]  # its own fields name it, whatever the lineage epoch says
    from ouroboros.dialogue_recall import OWNER_ACCOUNTS_UNREAD, label_authors

    try:
        named, notes = label_authors(Path(root), [(seq, row)]) if type(seq) is int else ({}, ())
    except Exception:  # an unread lineage stays that fact, never a failed read of the Reply
        named, notes = {}, ()
    if seq in named and all(note == OWNER_ACCOUNTS_UNREAD for note in notes):
        return named[seq]["label"]
    return LINEAGE_UNREAD_AUTHOR


def _proof(digest: str, text: str, chars: int) -> dict:
    return {AUTHORED_SOURCE: {"row_sha256": digest, "chars": chars, "sha256": sha256(text[:chars].encode("utf-8")).hexdigest()}}


def authored_source(root, row: dict, text: str) -> dict:
    """``{AUTHORED_SOURCE: proof}`` where ``text``, a Reply view of ``row``, opens with the row's authored words (those a
    selected passage of it quotes, ``excerpt_source_text``): the row's full digest, their length and their digest. Only a
    row a passage may quote (``_quotable``), never a card answer's reading; the words are the whole view, or the view is
    ``dialogue_provenance.dialogue_text``'s, which puts exactly them first and only the host's lines after them (the
    exact file tail the web composer generated from the row's own files, ``web_attachment_caption``; a notice, a reaction,
    the line naming what the row replies to). A prefix or a line that reads like the host's proves nothing: {} when
    unproven or empty."""
    from ouroboros.dialogue_provenance import agent_note_text, declared_author

    words = excerpt_source_text(row)
    first = agent_note_text(row) if declared_author(row) else str(row.get("text", ""))
    # The row's text is its words, or a web row's words then the one tail its own files generated (removed once, exactly,
    # by ``web_attachment_caption``); a line the author typed stays words, and no tail is matched by likeness.
    opens = first == words or (row.get("direction") == "in" and web_attachment_caption(row) == words
                                and not (declared_author(row) or project_answer_text(row) or media_caption(row)))
    if (words.strip() and text.startswith(words) and (text == words or opens) and _quotable(root, row)
            and not (row.get("card_press") or row.get("corpus_answer"))):
        return _proof(row_address(row)["row_sha256"], text, len(words))
    return {}


def _captured_source(reference: Mapping[str, Any], text: str) -> dict:
    """``authored_source`` of a selected passage's source as acceptance captured it (``ingress_reply``: an exact quotable
    row's authored words), by the full digest its reference recorded and its address names; {} without one."""
    digest = str(reference.get("row_sha256") or "")
    if (text.strip() and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
            and str(reference.get("address") or "").endswith("#" + digest[:12])):
        return _proof(digest, text, len(text))
    return {}


def corpus_reply_target(root: Any, reference: Any, *, held: Any = None) -> Dict[str, Any]:
    """The host-accepted target for an owner corpus, including a separately held card or bound source.
    This is neither a rendered source nor an authority check; an ordinary reference keeps its reader."""
    candidate = reference or held
    if isinstance(candidate, Mapping) and peer_reply.is_key(candidate.get("address")):
        return peer_reply.target(root, peer_reply.carry(candidate, held))
    if not reference and isinstance(held, Mapping) and str(held.get("address")).startswith(("platform message ", "replied message ")):
        return dict(held)  # what a chat message answers has no row of its own (``presence_message_facts.reply_target``)
    return accepted_work_card(candidate) or reply_target(root, reference)


def selected_reply_target(root, source, matching_deliveries):
    """Keep the selected row's accepted card preview, else its retained target or a later copy of its passage."""
    held = source.get("_owner_reply_target")
    if card := accepted_work_card(source.get("reply_to")) or accepted_work_card(held):
        return card  # a card preview cannot take a body from another delivery
    target = held if isinstance(held, Mapping) and held else reply_target(root, source.get("reply_to"))
    if not target.get("address") or has_source(target):
        return target
    return next((prior for prior in matching_deliveries if isinstance(prior, Mapping)
                 and (peer_reply.captured(prior) if peer_reply.is_key(target["address"]) else prior.get("text"))
                 and all(prior.get(key) == target.get(key) for key in ("address", "excerpt"))), target)


def delivery_reply(stored, held):
    """The saved row's reference as delivery carries it: the source acceptance captured stays beside it while ``held``
    names the same address and passage, never beside another's."""
    if isinstance(stored, dict) and peer_reply.is_key(stored.get("address")):
        return peer_reply.carry(stored, held)
    if not (isinstance(stored, dict) and isinstance(held, dict) and stored.get("excerpt")
            and held.get("address") == stored.get("address") and held.get("excerpt") == stored.get("excerpt")):
        return stored
    return {**stored, **{key: held[key] for key in SOURCE_KEYS if key != peer_reply.CAPTURE and key in held}}


def _card_display(root, row: dict) -> dict:
    """A late card's displayed text may describe an act or combine its label and submitted fields."""
    if row.get("direction") == "in" and (row.get("card_press") or row.get("late_answer")):
        from ouroboros.answer_facts import card_input

        return card_input(row, root)
    return {}


def _card_display_only(row: dict, card: dict) -> bool:
    # A quiz comment occupies its own bubble. A living form's bubble mixes the title/labels and values.
    return bool(card and (row.get("card_press") or card["source"] != "owner_mailbox"))


def card_reply_display(root, row: dict) -> str:
    """Host context for a whole-row Reply to a mixed or wordless card display, not the owner's speech."""
    card = _card_display(root, row)
    if not _card_display_only(row, card):
        return ""
    from ouroboros.answer_facts import press_record, submitted_fields_line
    from ouroboros.owner_words import OWNER_PRESS

    fields = submitted_fields_line(card.get("reply_to") or {})
    suffix = f"\n{fields}" if fields else ""
    if card["source"] == OWNER_PRESS:
        return press_record(card["content"], card.get("source_task_id"), who="the owner", card=card) + suffix
    if card["source"] == "owner_mailbox":
        return f"The owner's typed words on a card of task {card['source_task_id']}:\n{card['content']}" + suffix
    return card["content"] + suffix


def projection_fields(row: dict, root=None, *, progress: bool = False) -> dict:
    """Live and history fields from the same row. ``client_message_id`` names the submission answered;
    ``row_client_message_id`` names the outgoing row itself (e.g. ``relay:<id>:<task>``).
    Progress merges its frame's meta, including owner correlation, and has no such name."""
    from ouroboros.presence_message_facts import feed_facts

    fields = {key: row[key] for key in ("reply_to", "relay", "room_revisions") if isinstance(row.get(key), dict)}
    if root is not None and (reply := fields.get("reply_to")) and reply.get("project_notice") is True:
        fields["reply_to"] = _project_notice_preview(root, reply)
    if row.get("reply_to_relay"):
        fields["reply_to_relay"] = row["reply_to_relay"]
    # A host-fact ingress row (a call's opening) is the host's own row named by that id, as history keys it.
    if (row.get("direction") != "in" or isinstance(row.get("host_fact"), dict)) and not row.get("is_progress") \
            and row.get("client_message_id"):
        fields["row_client_message_id"] = str(row["client_message_id"])
    fields["row_address"] = format_address(row_address(row))
    fields["reply_author_label"], default_author = _reply_author(row, role=reply_role(row, progress=progress))
    if default_author:
        fields["reply_author_default"] = True
    if _card_display_only(row, _card_display(root, row)):
        fields["reply_excerpt_disabled"] = True
    return fields | feed_facts(row)


def _snippet(text) -> str:
    """A Reply's one-line preview: at most 160 characters, a longer text visibly cut; the address reads it all."""
    words = " ".join(str(text or "").split())
    return words if len(words) <= 160 else words[:159].rstrip() + "…"


def program_reply_preview(target: Mapping[str, Any]) -> str:
    """A proved program preview, or a locator: a Project notice's stored receipt contains no quoted words."""
    from ouroboros.dialogue_provenance import excerpt_citation, program_reply_locator

    address = target["address"]
    if target.get("project_notice") is True:
        author = target.get("author") or target.get("author_label") or "a program"
        return f"[Reply to {author} at {address}; original text not available in this read]"
    return excerpt_citation(target) or (
        f"[Program message from {target['author']} at {address}; reply preview, not owner words]\n{target['snippet']}"
        if target.get("author") and target.get("snippet") else program_reply_locator(target))


def drawn_words(text) -> str:
    """The words a question card draws of its Markdown ``text`` (chat_markdown.js), read by the host from the stored
    row, never a client's account: ``markdown_source.markdown_words``. A question's Reply preview and the quote over a
    later answer read it (DESIGN "Replies"); every other row's preview is its text as stored, as is a question's while
    the grammars cannot be loaded."""
    from ouroboros.markdown_source import MarkdownSourceError, markdown_words

    try:
        return markdown_words(text)
    except MarkdownSourceError:
        return str(text or "")


def _preview(text, shown=None) -> dict:
    """``snippet`` and, when it cuts what is shown, ``chars``: the source text's length, which only the model's reading
    of the reference states (``dialogue_provenance.relation_text``); the stored snippet stays the contract's. ``shown``
    is the words a person reads (a question's ``drawn_words``); the 160-character cut counts them."""
    full = str(text or "")
    words = full if shown is None else str(shown)
    return {"snippet": _snippet(words), **({"chars": len(full)} if len(" ".join(words.split())) > 160 else {})}


def _project_notice_preview(root, reply):
    """Only the UI projects the words into a saved Reply's preview; older readers keep its neutral receipt."""
    from ouroboros.host_notice import project_notice_skill, project_notice_words

    try:
        row, _ = resolve_row(root, str(reply.get("address") or ""))
        if row is not None and project_notice_skill(row) and (body := project_notice_words(row)):
            return {**reply, **_preview(body)}
    except (OSError, StoreError, ValueError):
        pass
    return {**reply, "snippet": "", "unresolved": True}


def project_answer_text(row: dict) -> str:
    """Authored words displayed instead of a Project lifecycle notice (project_answer.js).

    The stored System row still owns its identity; replies and search share only this presentation.
    """
    return str(row.get("completion_answer") or "") if row.get("type") in {
        "project_started", "project_handoff", "project_completion_summary"} else ""


REPLY_ROLES = ("user", "assistant", "system")


def _reply_author(row: dict, *, role: str | None = None) -> tuple[str, bool]:
    """A recorded label stays literal. Only the role's own fallback is interface text."""
    from ouroboros.dialogue_provenance import (author_words, declared_author, dialogue_speaker, place_machine_actor,
                                               recorded_speaker_name, row_author, row_provenance)
    from ouroboros.host_notice import project_notice_skill
    from ouroboros.presence_message_facts import feed_facts

    if author := declared_author(row):
        return author_words(author), False
    if project_notice_skill(row):
        return row_author(row)["label"], False
    if place_machine_actor(row):
        return dialogue_speaker(row), False
    if told := feed_facts(row):  # what they forwarded, by its writer first
        return f"{told['forwarded_from'] or 'an unnamed author'}, forwarded by {recorded_speaker_name(row) or 'author not recorded'}", False
    role = role or reply_role(row)
    # Older Place replies copied the participant into sender_label. Only user rows
    # identify their speaker by that field. Signed notices were handled above.
    if role == "user":
        if name := recorded_speaker_name(row):
            return name, False
        return ("author not recorded", False) if row_provenance(row) == "place" else ("You", True)
    return ("Ouroboros" if role == "assistant" else "System"), True


def reply_role(row: dict, *, progress: bool = False) -> str:
    """A Reply's display role, distinct from its author: lifecycle answers are assistant speech; stored receipts stay System."""
    if project_answer_text(row):
        return "assistant"
    if progress and row.get("role") in REPLY_ROLES:
        return row["role"]
    return "system" if row.get("role") == "system" else {"in": "user", "out": "assistant"}.get(
        row.get("direction"), "assistant" if progress and not row.get("direction") else "system")


def _legacy_progress_text(row: dict) -> str:
    # History displays imported narration from content. A recorded text still owns the newer row's source.
    return str(row["content"]) if "text" not in row and "content" in row else ""


def reference_from_row(row: dict, root=None, *, shown=None, progress: bool = False) -> dict:
    """The stored row as a Reply quotes it; ``progress`` comes from its physical stream, ``shown`` from a question card."""
    kind = str(row.get("type") or "message")
    # The address still hashes the raw System row of an authored lifecycle answer.
    answer = project_answer_text(row)
    # My human's recorded answer to a card reads as their choice, never the host frame the System row stores;
    # its role and address stay the row's, which room membership and saved stamps read.
    from ouroboros.dialogue_provenance import agent_note_text, program_source
    from ouroboros.host_notice import project_notice_skill
    from ouroboros.owner_relay import owner_text, quotable_owner_row
    chose = owner_text(row) if kind == "quiz_answer" and quotable_owner_row(row) else ""
    kind = ("question" if kind == "quiz" else "completion" if kind in
            {"project_completion_summary", "task_summary"} else
            "system" if "system" in (row.get("direction"), row.get("role")) else "message")
    role = reply_role(row, progress=progress)
    body = card_reply_display(root, row)  # the host's account of a card display, for its preview alone: the row is still its sender's
    from ouroboros.room_membership import reply_target_home
    address = row_address(row)
    failures = delivery_failures(row.get("attachments"))
    program = program_source(row)
    project_notice = bool(project_notice_skill(row))
    legacy_words = _legacy_progress_text(row) if progress else ""
    preview = (agent_note_text(row) if program in {"agent_note", "late_result"} and not project_notice
               else body or answer or chose or legacy_words or row.get("text") or row.get("caption"))
    if project_notice:  # the previous kernel can carry this snippet inside its system view
        from ouroboros.host_notice import project_notice_receipt

        preview = project_notice_receipt(project_notice_skill(row))
    if row.get("text_placeholder"):
        preview = ""
    if shown is None and row.get("type") == "quiz" and not body:
        shown = drawn_words(preview)  # its card draws Markdown
    quiz = row.get("quiz") if row.get("type") in {"quiz", "quiz_answer"} else None
    label, default_author = ((str(row.get("sender_label") or "You"), not row.get("sender_label"))
                             if chose else _reply_author(row, role=role))
    return {"address": format_address(address), "row_sha256": address["row_sha256"], "chat_id": address["chat_id"],
            **({"quiz_id": str(quiz["quiz_id"])} if isinstance(quiz, dict) and quiz.get("quiz_id") else {}),
            **({"program_source": program} if program else {}),
            **({"project_notice": True} if project_notice else {}),
            **({"quote_role": "user"} if chose else {}),
            "role": role, "author_label": label,
            **({"author_default": True} if default_author else {}),
            "kind": kind, **_preview(preview, shown),
            "ts": str(row.get("ts") or ""), "task_id": str(row.get("task_id") or ""),
            **({"attachment_failures": failures} if failures else {}),
            "target_home": reply_target_home(row)}


def resolve_reply(root, address: str, *, strict_transient: bool = False) -> dict:
    """Resolve a transport-neutral Reply address once, at acceptance."""
    if not isinstance(address, str):
        raise ValueError("reply_to must be an address string")
    if peer_reply.is_key(address):
        raise peer_reply.PeerLetterReplyInvalid("A letter part needs a Web selection.")
    if not address:
        return {}
    if address.startswith("task:"):
        from ouroboros.task_status import load_effective_task_result
        task_id = address[5:]
        try:
            task = load_effective_task_result(root, task_id, materialize_artifacts=False) if task_id else None
        except (OSError, StoreError) as exc:
            if strict_transient and isinstance(exc, (StoreBusy, StoreMigrating)):
                raise
            task = None
        if task:
            return {"address": address, "chat_id": int(task.get("chat_id") or 1), "role": "assistant",
                    "author_label": "Ouroboros", "author_default": True, "kind": "work_card",
                    **_preview(task.get("title") or task.get("text")),
                    "ts": str(task.get("updated_at") or task.get("started_at") or ""), "task_id": task_id,
                    "target_home": "work"}
    else:
        try:
            row, found = _visible_history_row(root, address, strict_transient=strict_transient)
        except (OSError, ValueError, StoreError) as exc:
            if strict_transient and isinstance(exc, (StoreBusy, StoreMigrating)):
                raise
            row = None
        if row:
            return reference_from_row(row, root, progress=found.get("source") == "progress")
    return {"address": address, "unresolved": True}


class ReplyExcerptUnavailable(ValueError):
    """Fresh acceptance could not resolve the exact authored source of a selected passage."""


class _WorkUnproven(ValueError):
    """The host could not finish proving whether a Reply addresses work (an unread or too long legacy chain, an
    unreadable task or binding). That proves neither work nor its absence: the Reply stays as sent, with no work key."""


def _reply_work(root, row: dict) -> str | None:
    """The addressed work of a Reply to ``row``, only where the host PROVED it: a work id (stamped, an explicit
    work card, a work-linked outgoing row; an unresolved work address stamps ``""``), or ``None`` for a proved
    ordinary row. Anything unproven raises ``_WorkUnproven``. A row this host accepted carries its own verdict
    (``work_task_id`` or ``ordinary``), so a new chain is never walked; only an old, unstamped web Reply link is
    followed, within a bound, and a walk the bound or a read cuts proves nothing."""
    seen = set()
    while row.get("direction") == "in":
        quote = row.get("reply_to")
        if not isinstance(quote, dict):
            return None
        if "work_task_id" in quote:
            return str(quote["work_task_id"] or "")  # a stamped fact, an unresolved work address included
        if quote.get("ordinary") is True:
            return None  # the host's own verdict at that acceptance; client text never carries it (reply_identity)
        if row.get("source") != "web":
            return None
        address = quote.get("address")
        if not isinstance(address, str) or quote.get("unresolved"):
            raise _WorkUnproven
        if quote.get("kind") == "work_card" and address == f"task:{quote.get('task_id') or ''}":
            if task_id := str(quote.get("task_id") or ""):
                return task_id
            raise _WorkUnproven
        if not address.startswith("row:") or address in seen or len(seen) >= _MAX_LEGACY_REPLY_HOPS:
            raise _WorkUnproven
        seen.add(address)
        parent, _ = resolve_history_row(root, address)  # an unreadable link is an error: it proves no work
        if parent is None:
            raise _WorkUnproven
        row = parent
    return _outgoing_reply_work(root, row)


_MAX_LEGACY_REPLY_HOPS = 16


def _outgoing_reply_work(root, row: dict) -> str | None:
    from ouroboros import conversation_lease
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_dialogue import ORIGIN_ADDRESSED_NOTICE_TYPES
    from ouroboros.task_results import load_task_result

    kind = row.get("type") or row.get("system_type") or ""
    task_id = str(row.get("task_id") or "")
    if (private_main_row(row) or row_provenance(row) == "place"
            or kind in (ORIGIN_ADDRESSED_NOTICE_TYPES | {"model_capability_notice"}) - {"relay_reply"}):  # its work is where a page draws it
        return None
    if linked := row.get("about_work_task_id"):
        return linked
    if not task_id:
        return None
    if row.get("card_row") or row.get("parent_task_id") or kind in {
        "project_started", "project_handoff", "project_completion_summary", "task_summary",
        "relay_entry", "relay_reply",
    }:
        return task_id
    from ouroboros.projects_registry import project_binding_for_task

    # A live direct author can move into a Project before saving any result.
    if project_binding_for_task(root, task_id, strict=True):
        return task_id
    task = load_task_result(root, task_id, strict=True)
    if task and peer_reply.is_card(row):
        from ouroboros.work_reply import letter_author_away

        return None if conversation_lease.owner_conversation_key(task) and not letter_author_away(task) else task_id
    if task:
        return task_id if not task.get("_is_direct_chat") or task.get("detached_at") else None
    direct_letter = row.get("_is_direct_chat") is True and peer_reply.is_card(row)
    return task_id if row.get("is_progress") and not direct_letter else None


class ReplyExcerptNotAuthored(ValueError):
    """The resolved source has no eligible authored body or caption."""


def reply_identity(metadata: dict, *, web_chat_id: int | None = None) -> dict:
    """The sender's part of a Reply. Never accept a client author, snippet, kind or routing fact."""
    address = metadata.get("reply_to", "")
    if peer_reply.is_selection(address):
        return peer_reply.selection(metadata, web_chat_id)
    if not isinstance(address, str):
        raise ValueError("reply_to must be an address string")
    ref = {"address": address} if address else {}
    if "reply_excerpt" in metadata:
        excerpt = metadata["reply_excerpt"]
        if not isinstance(excerpt, dict) or not address.startswith("row:"):
            raise ValueError("reply_excerpt needs an addressed message")
        text, start = excerpt.get("text"), excerpt.get("start_utf16")  # null: a chat reports the passage, not where it stands
        if (not isinstance(text, str) or not text.strip() or not (start is None or type(start) is int and 0 <= start <= 2**53 - 1)
                or re.search(r"[\ud800-\udfff]", text)):
            raise ValueError("reply_excerpt needs nonempty Unicode text and a nonnegative UTF-16 position or null")
        ref["excerpt"] = {"text": text, "start_utf16": start}
    return ref


def same_reply(root, stored: dict, requested: dict) -> bool:
    """A replay names the accepted source and passage, including every digest digit the sender supplied."""
    if stored.get("excerpt") != requested.get("excerpt"):
        return False
    saved, wanted = stored.get("address"), requested.get("address")
    if peer_reply.is_key(saved) or "letter_part" in requested:
        return peer_reply.same_selection(stored, requested)
    if saved == wanted and not requested.get("row_sha256"):
        return True
    if not saved or not wanted or stored.get("unresolved"):
        return False
    try:
        left, right = parse_address(saved), parse_address(wanted)
    except ValueError:  # task addresses and unresolved free-form addresses only compare literally
        return saved == wanted
    if (left["chat_id"], left["ts"]) != (right["chat_id"], right["ts"]):
        return False
    # Older accepted references only stored the display prefix. Read their source when a retry
    # supplies more digits than the acceptance recorded; never accept an unverified suffix.
    digest = stored.get("row_sha256") or left["row_sha256"]
    prefix = requested.get("row_sha256") or right["row_sha256"]
    if len(prefix) > len(digest):
        _, resolution = resolve_history_row(root, saved)
        digest = resolution.get("address", {}).get("row_sha256", "")
    return digest.startswith(prefix)


def media_caption(row: dict) -> str:
    """An explicit delivery caption, never the history row's generated fallback text."""
    caption = row.get("caption")
    return caption if row.get("type") in ("photo", "video", "document") and isinstance(caption, str) else ""


def excerpt_source_text(row: dict) -> str:
    """The authored source of a selected reply, not the generated preview for a whole-row reply."""
    from ouroboros.dialogue_provenance import agent_note_text, declared_author

    if declared_author(row):
        return agent_note_text(row)
    body = web_attachment_caption(row) if row.get("direction") == "in" else str(row.get("text") or "")
    return project_answer_text(row) or media_caption(row) or body


def excerpt_source_attachments(row: dict) -> list:
    """Files beside a selected source. Delivered documents record their download facts on the row, not in uploads."""
    files = copy.deepcopy(row["attachments"]) if isinstance(row.get("attachments"), list) else []
    if row.get("direction") == "out" and row.get("type") == "document" and row.get("filename"):
        files.append({"name": row["filename"], "mime": row.get("mime"), "size": row.get("size_bytes"),
                      **({"download_url": row["download_url"]} if row.get("download_url") else {})})
    return files


def _quotable(root, row: dict) -> bool:
    """Whether a passage of ``row`` may be selected: an authored message or an agent's note, never a relay, a card's
    display, a host fact, a placeholder or a progress row; or a Project lifecycle answer (``project_answer_text``)."""
    from ouroboros.dialogue_provenance import agent_note_text

    direction, kind = row.get("direction"), row.get("system_type")
    plain = (kind or row.get("type")) in {
        None, "", "message", "text", "main_notice", "relay_reply", "proactive_message"}
    body = plain and (web_attachment_caption(row) if direction == "in" else row.get("text"))
    note = kind == "agent_note_received" and agent_note_text(row).strip()
    authored = note or (direction in {"in", "out"} and row.get("role") != "system" and (body or media_caption(row).strip()))
    return bool(project_answer_text(row) or (
        authored and not any(row.get(key) for key in ("relay", "quiz", "host_fact", "text_placeholder", "is_progress"))
        and not _card_display_only(row, _card_display(root, row))))


def _letter_reference(root, row, chat_id):
    """Prove the progress row is here and stamp its local route before reading the part's words."""
    room = _strict_room(root, chat_id, {}, strict_transient=True)
    if room and history_row_destination(root, row, chat_id, *room)["state"] == "found":
        return _with_reply_work(root, row, reference_from_row(row, root, progress=True))
    return {}


def ingress_reply(root, metadata: dict, *, accepted: dict | None = None, strict_transient: bool = False,
                  route_work: bool = False, web_chat_id: int | None = None) -> dict:
    """Fresh selections require a real authored row (``_quotable``); a passage a chat reports without a position stands
    beside any other row's reference and refuses nothing. A duplicate compares with its original acceptance."""
    ref = reply_identity(metadata, web_chat_id=web_chat_id)
    if accepted is not None:
        return ref  # rejoin_or_refuse compares it before using the saved resolution
    if "letter_part" in ref:
        return peer_reply.resolve_selection(root, ref, web_chat_id, _letter_reference, _snippet)
    address = ref.get("address", "")
    selected = "excerpt" in ref
    if not selected and (not address or address.startswith("task:") or (not route_work and web_chat_id is None)):
        resolved = resolve_reply(root, address, strict_transient=strict_transient)
        return ({**resolved, "work_task_id": resolved.get("task_id", "")}
                if route_work and address.startswith("task:") else resolved)
    reported = selected and ref["excerpt"]["start_utf16"] is None
    try:
        row, resolved_at = (resolve_row(root, address) if selected else _visible_history_row(root, address))
    except (ValueError, StoreError, OSError) as exc:
        if selected and not reported:
            raise ReplyExcerptUnavailable("The quoted message is unavailable. Retry or clear the quote.") from exc
        row = None
    if reported and not (row and _quotable(root, row)):  # an ordinary Reply, its work and refusals included, beside the passage
        whole = ingress_reply(root, {"reply_to": address}, strict_transient=strict_transient, route_work=route_work, web_chat_id=web_chat_id)
        return {**whole, "excerpt": ref["excerpt"]}
    if not selected:
        if not row:
            return {"address": address, "unresolved": True}
        peer_reply.require_part(row, web_chat_id=web_chat_id)
        resolved = reference_from_row(row, root, progress=resolved_at.get("source") == "progress")
        return _with_reply_work(root, row, resolved) if route_work else resolved
    if row is None:  # resolve_row checks the room, timestamp and every supplied digest digit
        raise ReplyExcerptUnavailable("The quoted message is unavailable. Retry or clear the quote.")
    if not _quotable(root, row):
        raise ReplyExcerptNotAuthored("Only a passage of an authored chat message can be quoted")
    reference = {key: value for key, value in reference_from_row(row, root).items() if key != "chars"}
    source = excerpt_source_text(row)  # captured now, before the owner row is saved: delivery needs no later history read
    files = excerpt_source_attachments(row)
    resolved = {**reference, **_preview(source), "excerpt": ref["excerpt"], "text": source,
            "source_author": "Ouroboros" if project_answer_text(row) else _author(root, row, resolved_at.get("seq")),
            **({"attachments": files} if files else {})}
    return _with_reply_work(root, row, resolved) if route_work else resolved


def _with_reply_work(root, row, ref):
    try:
        work = _reply_work(root, row)
    except (ValueError, StoreError, OSError):
        return ref  # unproven: no verdict is stamped, and an unreadable source is never read as work
    return {**ref, "work_task_id": work} if work is not None else {**ref, "ordinary": True}


_BINDING_SOURCES = (None, {})


def _checksum_only_source(source: dict) -> bool:
    """A legacy ref that names its source only by its room and the words' checksum (no client id, no time)."""
    digest = source.get("text_sha256")
    return bool(isinstance(source.get("chat_id"), int) and not isinstance(source.get("chat_id"), bool)
                and not source.get("client_message_id") and not source.get("ts")
                and isinstance(digest, str) and len(digest) == 64
                and all(char in "0123456789abcdef" for char in digest))


def _origin_bindings(bindings, ts, client_id="", chat_id=None):
    """Narrow the immutable registry snapshot to candidate bindings before checking their source and room.

    A legacy ref can name its source by client id without a timestamp; one that names only its source room and
    the words' checksum is admitted for a lookup that names that same source room. A candidate is not a match:
    the batched physical resolver and the visibility/membership predicates decide."""
    global _BINDING_SOURCES
    snapshot, by_source = _BINDING_SOURCES
    if snapshot is not bindings:
        by_source = {}
        for task, binding in bindings.items():
            source = binding.get("source_ref") if isinstance(binding, dict) else None
            if not isinstance(source, dict):
                continue
            if source.get("ts"):
                key = ("ts", str(source["ts"]))
            elif source.get("client_message_id"):
                key = ("client_message_id", str(source["client_message_id"]))
            elif _checksum_only_source(source):
                key = ("chat_id", source["chat_id"])
            else:
                continue
            by_source.setdefault(key, {})[task] = binding
        _BINDING_SOURCES = bindings, by_source
    candidates = by_source.get(("ts", str(ts or "")), {})
    if client_id:
        candidates = candidates | by_source.get(("client_message_id", client_id), {})
    if chat_id is not None:
        candidates = candidates | by_source.get(("chat_id", chat_id), {})
    return candidates


def visible_source_reply(root, ref, chat_id, *, reply=None, row=None, display_row=None, visibility=None):
    """Main can quote its owner's local Project original. Other rooms need membership or a permitted copy.

    The preview's words cannot prove membership. History may lend its ``visibility`` cache for reservations only.
    """
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.owner_relay import quotable_owner_row
    from ouroboros.project_dialogue import (owner_message_ref_is_valid, project_origin_rows,
                                            resolve_owner_message_source, source_refs_for_project)
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import binding_origin_allowed, room_membership, row_rooms

    if row is None and not ref and not (isinstance(reply, dict) and reply.get("address")):
        return {}
    supplied_row = row is not None

    def read(rooms, projects):
        try:
            source = row
            # A shared live frame has one preview for all its appearances.
            destinations = {chat_id}
            if display_row is not None:
                destinations.update(row_rooms(chat_id, display_row, projects, rooms))
            if source is not None:
                written = _row_chat_id(source)
                for room in destinations - row_rooms(written, source, projects, rooms):
                    if room == 1 and supplied_row:
                        # A carried quote alone cannot establish a home in this store.
                        source, _ = resolve_row(root, row_address(source))
                        if source is None:
                            return {}
                    if not binding_origin_allowed(written, source):
                        return {}
                    if (room == 1 and (written == 1 or written in projects) and quotable_owner_row(source)
                            and history_row_destination(root, source, 1, projects, [], rooms)["state"] == "moved"):
                        continue
                    if room not in projects:
                        return {}
                    bindings = _origin_bindings(rooms.bindings, source.get("ts"),
                                                str(source.get("client_message_id") or ""), written)
                    refs = source_refs_for_project(root, room, bindings=bindings)
                    if not room_membership(room, projects, refs, rooms)(written, source):
                        return {}
                return reference_from_row(source, root)
            if isinstance(reply, dict) and destinations <= projects:
                # A verified copy from another drive is visible only where its binding projects it.
                candidates = _origin_bindings(rooms.bindings, parse_address(reply.get("address"))["ts"])
                bindings = [b for b in candidates.values()
                            if owner_message_ref_is_valid(ref_row := b.get("source_ref")) and ref_row.get("row_sha256")
                            and (not ref or ref_row == ref) and format_address(ref_row) == reply.get("address")]
                if all(project_origin_rows(root, room, bindings=bindings) for room in destinations):
                    return dict(reply)
        except (OSError, ValueError, StoreError):
            pass  # an unknown room or source cannot attest its visibility
        return {}

    try:
        if row is None:
            row = resolve_owner_message_source(root, ref) if ref else resolve_row(root, reply["address"])[0]
        return RoomResolver.read_source_reply(root, visibility, read)
    except (OSError, ValueError, StoreError):
        return {}


def shown_reply_fields(root, chat_id, row, fields, *, visibility=None):
    """The quote room ``chat_id`` shows on ``row``, a stored row or its live frame: the row's own Reply, rechecked
    where the host generated it (``projected_reply_fields``), else, on my human's answer, the question it answered
    (``question_quote``). Display only: room evidence, recall and a model's context keep the stored relations. A
    live frame other rooms also show (``also_rooms``) has one preview for all of them, so it takes no room's
    question; each room's read draws its own. ``visibility`` is the read's cache."""
    reply = fields.get("reply_to")
    if (row.get("direction") == "in" and not (isinstance(reply, dict) and reply.get("address"))
            and not fields.get("also_rooms") and (quote := question_quote(root, chat_id, row, visibility))):
        fields["reply_to"] = quote
        return fields
    return projected_reply_fields(root, chat_id, row, fields, visibility=visibility)


def owner_frame_fields(root, chat_id, row) -> dict:
    """What a live frame of one accepted owner row carries beside its words, alike from both local producers (a late
    delivery's echo, ``task_decision.deliver_as_owner_message``; a named source's frame, ``message_ingress``): its
    identity, the other rooms it reaches (``frame_rooms``) and the quote the history of room ``chat_id`` shows."""
    from ouroboros.room_appearances import frame_rooms

    return shown_reply_fields(root, chat_id, row, {**projection_fields(row, root), **frame_rooms(root, row)})


def projected_reply_fields(root, chat_id, row, fields, *, visibility=None):
    """Recheck a generated quote at its history or pointer destination. Explicit relay replies keep their source."""
    reply = fields.get("reply_to")
    if (not isinstance(reply, dict) or not isinstance(reply.get("address"), str)
            or row.get("reply_to_relay") or row.get("type") == "relay_entry"):
        return fields
    # Older task speech and file/quiz rows kept the host's owner quote without the origin marker.
    origin = (row.get("origin_reply") or row.get("type") == "project_completion_summary" or
              (row.get("task_id") and row.get("direction") in {"out", "system"}
               and (reply.get("quote_role") or reply.get("role")) == "user"))
    if origin:
        cache = visibility if visibility is not None else {}
        key = ("source_reply", str(root), chat_id, reply["address"])
        if key not in cache:
            cache[key] = visible_source_reply(root, None, chat_id, reply=reply, visibility=visibility)
        if cache[key]:
            fields["reply_to"] = cache[key]
        else:
            fields.pop("reply_to")
    return fields


def origin_reply(root, task_id: str, metadata=None, *, chat_id=1, binding_fallback=False, display_row=None) -> dict:
    """Host reference to the work's origin, when its final destination can show it."""
    if not task_id or not root:
        return {}
    from ouroboros.task_status import load_effective_task_result
    try:
        supplied = metadata if isinstance(metadata, dict) else {}
        task = supplied if isinstance(supplied.get("metadata"), dict) else (
            load_effective_task_result(root, task_id, materialize_artifacts=False) or {})
        held = task.get("metadata") or {}
        saved = task.get("origin_message_ref") or held.get("origin_message_ref")
        ref = supplied.get("origin_message_ref") or saved
        if not ref and binding_fallback:
            from ouroboros.projects_registry import project_binding_for_task
            ref = (project_binding_for_task(root, task_id, strict=True) or {}).get("source_ref")
        if isinstance(ref, dict) and ref:
            snapshot = held.get("origin_message_snapshot") or {}
            reply = snapshot.get("reply") if ref == saved and isinstance(snapshot, dict) and snapshot.get("projectable") is True else None
            return visible_source_reply(root, ref, chat_id, reply=reply, display_row=display_row)
    except (OSError, ValueError, StoreError):
        pass
    return {}


def _origin_row(root, task_id: str, metadata=None):
    if not task_id or not root:
        return None
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.project_dialogue import resolve_owner_message_source
    try:
        task = metadata or load_effective_task_result(root, task_id, materialize_artifacts=False) or {}
        ref = task.get("origin_message_ref") or (task.get("metadata") or {}).get("origin_message_ref")
        return resolve_owner_message_source(root, ref) if ref else None
    except StoreError:
        return None


def telegram_reply_room(root, ref: dict, ingress_chat: int) -> tuple:
    """Where an accepted owner-bot Reply runs, ``(room, decided)``: ``0`` keeps the ordinary turn of its own
    conversation, a Project's chat id opens a separate turn there, ``None`` refuses it without routing it anywhere.

    Only a confirmed Project target opens a turn: the room its work lives in (``RoomResolver``: its binding, else
    its admission) or, for a row no work owns, the room it was written in, as ``room_membership.reply_target_room``
    decides it. A retired or deleted Project there refuses the Reply, never sends it to Main. Everything else stays
    the ordinary turn of this conversation: the owner's own words, Main and this conversation, a question (its card
    is its answer's door), a row no room owns (``target_home`` ``none``). The private chat's physical id
    (``ingress_chat``) and a local room id are different facts that can be equal: an id they share is this
    conversation's unless that Project's work is proven (``_project_work_here``). A target the store cannot find or
    read now is an ordinary turn too, but ``decided`` False: nothing records a room it could not name. Unreadable
    registry or origin state raises."""
    if not isinstance(ref, dict) or not ref or ref.get("unresolved"):
        return 0, False
    if ref.get("role") == "user" or ref.get("kind") == "question":
        return 0, True
    from ouroboros.contracts.chat_id_policy import is_project_chat_id
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import TARGET_ABSENT, TARGET_ROOM, TARGET_UNKNOWN, TARGET_WORK, reply_target

    rooms = RoomResolver(root, strict=True)
    home, task, chat = reply_target(rooms, ref)
    if home in (TARGET_ABSENT, TARGET_UNKNOWN):
        return 0, False
    room = int(rooms(task) or 0) if home == TARGET_WORK and task else chat if home == TARGET_ROOM else 0
    if room == 1 or not is_project_chat_id(room):
        return 0, True
    if room == ingress_chat:  # the number this conversation and a Project share: the Project's only when proven
        proven = _project_work_here(root, rooms, task, room) if home == TARGET_WORK and task else False
        if not proven:
            return 0, proven is not None
    project = reserved_project_for_chat(root, room)
    if not project and home == TARGET_ROOM:
        return 0, True  # a written connector conversation is not itself a Project reservation
    return (room if project.get("lifecycle") == "active" else None), True


def _project_work_here(root, rooms, task: str, chat: int):
    """Whether a work whose room bears the owner's private chat number is proven that Project's: a Project binding on
    its lineage, or a root begun by a word written in that room or by the owner bot's Reply the host gave that very
    room; never this conversation's own turn (False). None when the message that began it cannot be named: nothing
    proves either room. The owner message is read by its host reference; unreadable raises."""
    from ouroboros.project_dialogue import resolve_owner_message_source
    from ouroboros.projects_registry import project_chat_for_task

    lineage = rooms.lineage(task)
    top = str(lineage.get("root_task_id") or task)
    if any(project_chat_for_task(root, tid, strict=True) == chat  # read now: unreadable raises, never "not proven"
           for tid in {task, str(lineage.get("parent_task_id") or ""), top} if tid):
        return True
    ref = _origin_ref(root, top)
    row = resolve_owner_message_source(root, ref) if ref else None
    if not row:
        return None
    if not telegram_chat_row(row.get("source"), row.get("chat_id"), row.get("client_message_id")):
        return True
    reply = row.get("reply_to")
    return isinstance(reply, dict) and reply.get("telegram_room_chat_id") == chat


def telegram_chat_row(source, chat_id, client_message_id) -> bool:
    """Whether an owner message is one the Telegram bridge took in its own chat (``tg:[<bot>:]<chat>:<message>``):
    its chat id is that Telegram chat's physical address, never a room's, whatever room bears the same number.
    A message the host delivers into a room on the owner's behalf (a late answer, a card press) is the room's."""
    parts = str(client_message_id or "").split(":")
    return source == TELEGRAM_SOURCE and parts[0] == "tg" and len(parts) in (3, 4) and parts[-2] == str(chat_id)


def bundled_bridge(root) -> bool:
    """Whether the one skill named ``telegram`` here is the bundled bridge, seeded from the application's own
    release (``skill_loader._classify_skill_source``: ``native``): a same-named skill from any other source, or two
    of that name, is an ordinary transport whose Replies are ordinary references."""
    from pathlib import Path

    from ouroboros.config import SKILL_SOURCE_NATIVE
    from ouroboros.skill_loader import discover_skill_identity

    try:
        found = discover_skill_identity(Path(root), "telegram")
    except Exception:
        return False
    return len(found) == 1 and found[0].source == SKILL_SOURCE_NATIVE and not found[0].identity_collision


def exact_reply_ingress(root, source, chat_id, client_message_id, transport) -> bool:
    """Whether an accepted owner Reply has its room decided (``telegram_reply_room``): the bundled bridge's
    (``bundled_bridge``), under the bot-qualified address it proves (``proven_address``). Any other Reply, the
    bridge's older botless ids included, stays an ordinary reference."""
    row = {"source": source, "direction": "in", "transport": transport, "client_message_id": client_message_id,
           "chat_id": chat_id}
    return source == TELEGRAM_SOURCE and bool(proven_address(row)) and bundled_bridge(root)


def keeps_binding(msg: dict) -> bool:
    """Whether an inbound row leaves its room's binding as it was: the host's delivery of the owner's Telegram act (a
    late answer, a card press, an exact room reply) or a program's accepted words (an agent's note, a ``/late_result``
    report) neither bind that room nor clear another connector's binding (a Telegram act's own address:
    ``turn_reply_transport``; what a program's words open answers in the app: ``program_turn``)."""
    from ouroboros.dialogue_provenance import declared_author

    meta = msg.get("task_metadata") if isinstance(msg.get("task_metadata"), dict) else {}
    accepted = msg.get("accepted_source_row") if isinstance(msg.get("accepted_source_row"), dict) else {}
    reply = accepted.get("reply_to")
    return bool(declared_author(accepted)) or (msg.get("source") == TELEGRAM_SOURCE and bool(
        meta.get("late_answer") or meta.get("card_press") or
        (isinstance(reply, dict) and type(reply.get("telegram_room_chat_id")) is int and reply["telegram_room_chat_id"] > 0)))


def proven_address(row: dict) -> dict:
    """Where the bundled bridge accepted one owner row: ``kind``, ``conversation_id`` and ``bot_id``, never an anchor.

    The row's own facts must agree exactly: its ``tg:<bot>:<chat>:<message>`` id, the chat it was accepted in and
    its transport (whose ``bot_id`` a row accepted before the bridge sent it may lack). A botless id proves no bot:
    ``{}``, as for every other row, and nothing is guessed."""
    transport, parts = row.get("transport"), str(row.get("client_message_id") or "").split(":")
    if not (row.get("source") == TELEGRAM_SOURCE and row.get("direction") == "in" and isinstance(transport, dict)
            and transport.get("kind") == "telegram" and len(parts) == 4 and parts[0] == "tg" and parts[1].isdigit()):
        return {}
    chat = str(transport.get("conversation_id") or "")
    if parts[2] != chat or str(row.get("chat_id")) != chat or transport.get("bot_id", parts[1]) != parts[1]:
        return {}
    return {"kind": "telegram", "conversation_id": chat, "bot_id": parts[1]}


def exact_reply_transport(row: dict) -> dict:
    """The address one accepted exact Reply gives its own turn, with its strict anchor; ``{}`` for any other row.

    Only the bundled bridge's owner row the host sent to a Project (``telegram_room_chat_id``) qualifies: its
    ``proven_address``, marked ``reply``, and in ``exact_reply`` the owner's message id with the card he pressed
    or the helper his Reply was about (skills/telegram/SKILL.md). The room's own binding stays as it is."""
    reply, transport, address = row.get("reply_to"), row.get("transport"), proven_address(row)
    room = reply.get("telegram_room_chat_id") if isinstance(reply, dict) else None
    owner = transport.get("owner_message_id") if address else None
    if (type(room) is not int or room <= 0 or type(owner) is not int or owner <= 0
            or str(row["client_message_id"]).rsplit(":", 1)[1] != str(owner)):
        return {}
    exact, card = {"owner_message_id": owner}, transport.get("reply_card_message_id")
    child = transport.get("reply_child_task_id")
    if type(card) is int and card > 0:
        exact["card_message_id"] = card
    if isinstance(child, str) and child:
        exact["child_task_id"] = child
    return {**address, ADDRESS: REPLY_ADDRESS, "exact_reply": exact}


def decided_reply_address(row: dict) -> dict:
    """Where a routing notice about an accepted owner-bot Reply the host gave a Project, or refused, answers it: the bot
    and chat that took it, marked ``reply``, without an anchor; ``{}`` for any other row (its binding stays)."""
    reply = row.get("reply_to")
    address = proven_address(row) if isinstance(reply, dict) and reply.get("telegram_room_chat_id", 0) != 0 else {}
    return {**address, ADDRESS: REPLY_ADDRESS} if address else {}


def _origin_ref(root, task_id: str):
    """The owner message that began ``task_id``: as its live turn or running task holds it, else its stored result."""
    from supervisor.active_activity import get_direct_activity_registry

    activity = get_direct_activity_registry().get(task_id)
    if activity is not None:
        ref = activity.origin_message_ref
    else:
        task = _turn_task(root, task_id)
        ref = task.get("origin_message_ref") or (task.get("metadata") or {}).get("origin_message_ref")
    return ref if isinstance(ref, dict) else None


TURN_ADDRESS = "exact_reply_transport"  # the turn's own: the host's at acceptance, never a sender's


def with_turn_address(metadata, row: dict) -> dict:
    """The task metadata of the turn ``row`` begins, carrying that row's ``exact_reply_transport`` (and no other value
    under its key): every delivery of the turn reads it from the turn itself (``turn_reply_transport``)."""
    meta = {key: value for key, value in (metadata or {}).items() if key != TURN_ADDRESS}
    exact = exact_reply_transport(row)
    return {**meta, TURN_ADDRESS: exact} if exact else meta


def _turn_task(root, task_id: str, *, live_only: bool = False) -> dict:
    """The live task (including a parked or inline turn for ``live_only``), or its effective result."""
    from supervisor import queue

    with queue._queue_lock:
        running = queue.RUNNING.get(task_id)
        parked = next((item for item in queue.PENDING if item.get("id") == task_id), None) \
            if running is None and live_only else None
    if running is not None:
        return running.get("task") or {}
    if parked is not None:
        return parked
    if live_only:
        from supervisor.workers import direct_chat_turn

        return direct_chat_turn(task_id) or {}
    from ouroboros.task_status import load_effective_task_result

    return load_effective_task_result(root, task_id, materialize_artifacts=False) or {}


def _turn_metadata(task: dict) -> dict:
    meta = task.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _subagent_root(task: dict) -> str:
    return str(task.get("root_task_id") or task.get("parent_task_id") or "") if task.get("delegation_role") == "subagent" else ""


def turn_reply_transport(root, task_id: str, *, anchor: bool = True, strict: bool = False, live_only: bool = False) -> dict:
    """Where everything ``task_id``'s turn sends goes (its answer, questions, media, cards, typing; progress and its
    end's notice without the anchor, ``anchor`` False), when the owner's Telegram chat began it: an accepted exact
    Reply's address with its strict anchor, as the host accepted it and the turn carries it from its start
    (``TURN_ADDRESS``), so no read of the source row is needed; his late answer to a question there, the bot and
    chat that answer came from (``late_telegram_surface``). A helper inherits its root's surface without the root's
    anchor. ``{}`` for every other turn: the room's binding, as before.
    Ordinary host progress checks only live provenance (``live_only``). If unreadable, return ``{}`` or raise in strict mode."""
    if not root or not task_id:
        return {}
    try:
        task = _turn_task(root, task_id, live_only=live_only)
        address = reply_transport_from_metadata(root, _turn_metadata(task), anchor=anchor, strict=strict)
        if not address and (root_id := _subagent_root(task)) and root_id != task_id:
            parent = _turn_task(root, root_id, live_only=live_only)
            address = reply_transport_from_metadata(root, _turn_metadata(parent), anchor=False, strict=strict)
        return address
    except (OSError, ValueError, TypeError, StoreError):
        if strict:
            raise
        return {}


def reply_transport_from_metadata(root, metadata: dict, *, anchor: bool = True, strict: bool = False) -> dict:
    """Read the host's per-turn surface by value, separate from the room's binding."""
    carried = metadata.get(TURN_ADDRESS)
    if not (isinstance(carried, dict) and carried.get(ADDRESS) == REPLY_ADDRESS):
        from ouroboros.owner_quiz import late_telegram_surface

        surface = late_telegram_surface(root, metadata.get("late_answer"), strict=strict)
        carried = {**surface, ADDRESS: REPLY_ADDRESS} if surface else {}
    if not (carried.get("kind") == "telegram" and str(carried.get("conversation_id") or "").lstrip("-").isdigit()
            and str(carried.get("bot_id") or "").isdigit()):
        return {}
    address = {key: carried[key] for key in ("kind", "conversation_id", "bot_id", ADDRESS)}
    if anchor and isinstance(carried.get("exact_reply"), dict):
        address["exact_reply"] = dict(carried["exact_reply"])
    return address


def program_turn(root, task_id: str, *, live_only: bool = False, root_task_id: str = "") -> bool:
    """Whether a program's words (an agent's note, a ``/late_result`` report) opened ``task_id``'s turn, or its root's
    for a helper: nobody on a connector asked it, so what it says, shows or asks stays in the app. Its senders publish
    no event (a connector may mirror even an empty address). A host lifecycle card can name a helper's root before
    that helper has a record. An unreadable record proves no program turn here."""
    if not root or not task_id:
        return False
    try:
        task = _turn_task(root, task_id, live_only=live_only)
        root_id = _subagent_root(task) if task else str(root_task_id or "")
        if root_id and root_id != task_id:
            task = _turn_task(root, root_id, live_only=live_only)
        return bool(task.get("admission_author"))
    except (OSError, ValueError, TypeError, StoreError):
        return False


def delivery_transport(root, bound: dict, task_id) -> dict:
    """What a live question, medium, card or typing of ``task_id`` carries: the address of an accepted exact Reply's
    own turn first (it wins on that turn and leaves ``bound``, the room's binding, as it is), else the binding.
    Its answer takes the same address at the send seam (``answer_reference``)."""
    return turn_reply_transport(root, str(task_id or "")) or bound


def answer_reference(root, meta: dict, task_id: str, *, is_progress: bool, chat_id=1, display_row=None,
                     strict_transport: bool = False) -> None:
    """The send seam's quote and address for one answer of ``task_id`` (``meta``, set only where absent): it quotes
    the owner message that began its turn (``origin_reply``, best effort), and answers where that turn's own address
    says (``turn_reply_transport``), its own row read or not. A row naming another source keeps the quote it names and
    the room's binding; a host receipt names its address itself (``host_operation_reply_kwargs``). A required
    answer resolving its own address defers if the record is unreadable; progress gets its address separately."""
    if is_progress:
        return
    explicit = "reply_to" in meta
    if not explicit and (reply := origin_reply(root, task_id, meta, chat_id=chat_id, display_row=display_row)):
        meta.update(reply_to=reply, origin_reply=True)
    if (not explicit or not meta["reply_to"]) and (exact := turn_reply_transport(
            root, task_id, strict=strict_transport and "transport" not in meta)):
        meta.setdefault("transport", exact)
    elif ((row := _origin_row(root, task_id, meta if meta.get("origin_message_ref") else None))
          and telegram_chat_row(row.get("source"), row.get("chat_id"), row.get("client_message_id"))
          and not (row.get("reply_to") or {}).get("telegram_room_chat_id")):
        meta["logical_room_chat_id"] = 1  # physical owner turn, independent of a coincident Project number


def _helper_card(meta: dict, role: str, system_type: str, *, is_progress: bool) -> bool:
    """A helper's lifecycle card or typed notice, not its ordinary narration or final report."""
    child = meta.get("delegation_role") == "subagent"
    notice = child and (role == "system" and (bool(meta.get("card_row")) or system_type == "terminal_incident")
                        or (not is_progress and role != "system" and bool(system_type)))
    return bool(meta.get("subagent_event") or notice)


def _mirror_helper(bound: dict, address: dict) -> dict:
    """Keep the room binding beside the helper card's parallel route to its root's phone: ``telegram_root``
    is read only by the bundled bridge, so another connector bound to the room still gets the row."""
    return {**bound, "telegram_root": address} if bound else address


def live_transport(root, meta: dict, room_binding: Callable[[], dict], task_id: str, *, role: str, system_type: str,
                   is_progress: bool) -> dict:
    """What a row's live frame carries, after its rows are written (never stored): a helper's card or notice
    and its root's address, which alone needs the room's binding read. With a binding, the address rides
    beside it (``telegram_root``, read only by the bundled bridge, so another connector bound there keeps
    the row); an exact Reply's turn's progress gets where its answer goes but without the anchor, so Silent
    mode replaces it as before; ``{}`` for any other row (a line about a reply that waits for its model names its own
    address, ``reply_wait``). An ordinary host status has a room even without a live turn and never reloads completed
    work to find a Telegram route."""
    if _helper_card(meta, role, system_type, is_progress=is_progress):
        root_id = str(meta.get("root_task_id") or meta.get("parent_task_id") or "")
        if address := turn_reply_transport(root, root_id, anchor=False) or telegram_root_address(root, root_id):
            return _mirror_helper(room_binding(), address)
    if not (is_progress and task_id):
        return {}
    return turn_reply_transport(root, task_id, anchor=False, live_only=role == "system")


def delegated_activity_transport(root, task_id: str, bound: dict, meta: dict, *, role: str, system_type: str) -> dict | None:
    """Resolve only delegated activity, even after Stop. Unknown, incomplete or program-opened stays app-only.

    A live admission row is complete for the opener field. A saved result must attest the opener's owner ingress
    or explicitly non-direct origin: a first cancellation row may lack both. Use its own lineage and Reply route,
    never the frame's hint naming another tree."""
    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.task_results import load_task_result

    if not root or not task_id:
        return None
    try:
        with acquisition_budget(0):
            live = _turn_task(root, task_id, live_only=True)
            task = live or load_task_result(root, task_id, strict=True) or {}
            root_id = _subagent_root(task)
            if root_id and root_id != task_id:
                live = _turn_task(root, root_id, live_only=True)
                opener = live or load_task_result(root, root_id, strict=True) or {}
            else:
                opener = task
            if (not opener or opener.get("delegation_role") == "subagent" or opener.get("admission_author")
                    or task.get("admission_author") or (not live and opener.get("_is_direct_chat") is not False
                                                       and not run_origin(opener)["owner_ingress"])):
                return None
            if "transport" in meta:
                return bound  # the bridge applies that explicit address, once the turn is shown to have an audience
            card = _helper_card(meta, role, system_type, is_progress=True)
            address = (reply_transport_from_metadata(root, _turn_metadata(task), anchor=False)
                       if not card and task is not opener else {})
            address = address or reply_transport_from_metadata(root, _turn_metadata(opener), anchor=False)
            if card:
                address = address or telegram_root_address(root, root_id or task_id, record=opener)
            return _mirror_helper(bound, address) if card and address else address or bound
    except (OSError, ValueError, TypeError, StoreError):
        return None


def telegram_root_address(root, root_task_id: str, *, record: dict | None = None) -> dict:
    """Where the bundled bridge accepted the owner message that began ``root_task_id``: its ``proven_address``,
    marked ``root``, never that message's anchor; ``{}`` when it came another way or proves no bot and chat.
    If the caller already read that turn's record, use its reference without reopening task storage."""
    if not root or not root_task_id:
        return {}
    from ouroboros.project_dialogue import resolve_owner_message_source

    try:
        ref = _origin_ref(root, root_task_id) if record is None else (
            record.get("origin_message_ref") or _turn_metadata(record).get("origin_message_ref"))
        row = resolve_owner_message_source(root, ref) if ref else None
    except (OSError, ValueError, TypeError, StoreError):
        return {}
    address = proven_address(row) if row else {}
    return {**address, ADDRESS: ROOT_ADDRESS} if address else {}


def resolve_progress_row(root, address):
    """Progress uses the same persisted-row hash, found by its indexed chat and time.

    A missing or ambiguous row answers None, as a chat row that does not resolve does."""
    return resolve_row(root, address, stream="progress")[0]


def question_key(row) -> tuple | None:
    """``(asker, quiz id)`` of a published question card row, else None."""
    quiz = row.get("quiz") if row.get("type") == "quiz" else None
    key = (str(row.get("task_id") or ""), str(quiz.get("quiz_id") or "")) if isinstance(quiz, dict) else ("", "")
    return key if all(key) else None


def published_question(root, task: str, quiz_id: str, cache=None):
    """The card ``quiz_id`` of ``task`` as published (``message_bus.send_quiz``): one exact lookup of its name, else,
    for a card published before cards were named, the asker's cards — read once per ``cache`` (a read's) for every
    question of that asker, a legacy question published as two different rows, in one room or two, quoting nowhere
    (``published_question_addresses``'s rule; one row read twice is one); None when neither holds it.
    That read needs the whole chat history readable (no archive still importing, no skipped line: ``range_coverage``,
    checked once per ``cache`` before any scan, since an import that ends mid-scan proves nothing); otherwise it
    finds no card. Without ``cache`` the fallback stops at its first exact hit: an ordinary single lookup reads no more
    of the asker's history than before."""
    from ouroboros import dialogue_store as ds

    for entry in ds.iter_probes(root, "chat", [("client_message_id", f"quiz_publication:{task}:{quiz_id}")]):
        if question_key(entry.row) == (task, quiz_id):
            return entry
    if cache is None:  # the ordinary single lookup: first exact hit, never the asker's whole history
        for entry in ds.iter_probes(root, "chat", [("task_id", task)]):
            if question_key(entry.row) == (task, quiz_id):
                return entry
        return None
    if ("chat_whole",) not in cache:  # a legacy card not read yet may be the same question in another room
        coverage = ds.range_coverage(root, "chat")
        cache[("chat_whole",)] = coverage["imported"] and not coverage["gaps"]
    if ("asker_cards", task) not in cache:
        cards = cache[("asker_cards", task)] = {}
        addresses: dict = {}
        for entry in ds.iter_probes(root, "chat", [("task_id", task)]) if cache[("chat_whole",)] else ():
            if (key := question_key(entry.row)) and key[0] == task:
                addresses.setdefault(key[1], set()).add(format_address(row_address(entry.row)))
                cards.setdefault(key[1], entry)
        for quiz, rows in addresses.items():
            if len(rows) > 1:  # one legacy question, two rows: ambiguous, never a guess by insertion order
                cards.pop(quiz)
    return cache[("asker_cards", task)].get(quiz_id)


def published_question_addresses(root, questions, *, legacy=frozenset()) -> dict:
    """``(asker, quiz id) -> row address`` of each ``(asker, quiz id, publication chat)`` question whose card is one
    row, standing in the chat its proven ``publication_chat_id`` fixed: where it was published, whatever room shows
    it now, so a work moved to a Project still quotes its card in Main. One lookup of the cards' names
    (``quiz_publication:<asker>:<quiz>``); for the ``legacy`` keys (one task's current questions in its detail, never
    a census), a card published before cards were named is sought among its asker's rows once the whole chat history
    is readable (``published_question``'s rule). Two different rows, in one room or two, are no address; one row read
    twice (an archive and its import) is one. Unreadable is no address: the question stands, never a guessed one."""
    from ouroboros import dialogue_store as ds

    wanted = {(str(task), str(quiz)): chat for task, quiz, chat in questions if task and quiz and type(chat) is int}
    seen: dict = {}

    def take(entry, keys, named=False):
        key = question_key(entry.row)
        if key in keys and (not named or entry.row.get("client_message_id") == "quiz_publication:%s:%s" % key):
            seen.setdefault(key, {})[format_address(row_address(entry.row))] = entry.row.get("chat_id")

    try:
        names = [("client_message_id", f"quiz_publication:{task}:{quiz}") for task, quiz in sorted(wanted)]
        for entry in ds.iter_probes(root, "chat", names) if names else ():
            take(entry, wanted, named=True)
        unnamed = {key for key in wanted if key not in seen and key in legacy}
        if unnamed and (coverage := ds.range_coverage(root, "chat"))["imported"] and not coverage["gaps"]:
            for entry in ds.iter_probes(root, "chat", [("task_id", task) for task in sorted({k[0] for k in unnamed})]):
                take(entry, unnamed)
    except (OSError, StoreError):
        return {}
    return {key: address for key, rows in seen.items() if len(rows) == 1
            for address, chat in rows.items() if chat == wanted[key]}


def name_question_copies(root, copies) -> None:
    """Each census copy ``(pointer, proven publication chat)`` of a Project question (Main's counter, a waiting work),
    shown before any history page, carries its card's ``row_address`` by one lookup of their names, so its Reply quotes
    that row from the first show; a copy that lookup cannot place keeps none (its opening reads the detail)."""
    found = published_question_addresses(root, [(row["task_id"], row["quiz_id"], chat) for row, chat in copies])
    for row, _chat in copies:
        if address := found.get((row["task_id"], row["quiz_id"])):
            row["row_address"] = address


def saved_decisions(root, keys) -> dict:
    """``(asker, quiz id) -> row``: each question's saved answer or closure, by the name its writer gives it
    (``quiz_answer:<asker>:<quiz>``, ``quiz_closed:<asker>:<quiz>``), all in one lookup: what settles a card whose
    question block has gone while no page read holds its answer. A read that fails raises: unknown is no open card."""
    from ouroboros import dialogue_store as ds

    names = {f"{kind}:{asker}:{quiz}": (asker, quiz) for asker, quiz in keys for kind in ("quiz_answer", "quiz_closed")}
    found: dict = {}
    for entry in ds.iter_probes(root, "chat", [("client_message_id", name) for name in sorted(names)]):
        key, quiz = names.get(str(entry.row.get("client_message_id") or "")), entry.row.get("quiz")
        if (key and entry.row.get("type") in {"quiz_answer", "quiz_closed"} and entry.row.get("task_id") == key[0]
                and isinstance(quiz, dict) and quiz.get("quiz_id") == key[1]):
            found.setdefault(key, entry.row)
    return found


def quiz_question_row(root, answer, *, answer_seq):
    """The stored question displaying this exact answer, by asker and quiz id, never a source-ref copy."""
    from ouroboros import dialogue_positions as dp, dialogue_store as ds

    task, quiz = str(answer.get("task_id") or ""), answer.get("quiz")
    if answer.get("type") != "quiz_answer" or not task or not isinstance(quiz, dict) or not quiz.get("quiz_id"):
        return None
    if (entry := published_question(root, task, str(quiz["quiz_id"]))) is not None:
        return entry
    # On a miss, the question could still be in the unread history preceding its answer.
    ds.require_imported(root, "chat", upper=answer_seq)
    if dp.skipped_between(root, "chat", upper=answer_seq):
        raise StoreError("Question history source unavailable")
    return None


def history_row_anchor(root, address, thread_id, project_ids, source_refs, rooms):
    """Resolve the destination and keep the same question receipt for paging at an exact answer."""
    row, target = resolve_history_row(root, address)
    if row is None:
        return target, None
    if row.get("type") == "quiz_answer":
        question = quiz_question_row(root, row, answer_seq=target["seq"] if target["source"] == "chat" else None)
        if question is None:
            return {"state": "unavailable"}, None
        row, source_refs = question.row, []  # a Project selecting the answer does not host its card
        target["question"] = question
    try:
        destination = history_row_destination(root, row, thread_id, project_ids, source_refs, rooms)
    except ValueError:
        raise StoreError("Project room authority unavailable") from None
    return destination, target


def history_row_destination(root, row, thread_id, project_ids, source_refs, rooms):
    """Prefer a real occurrence in this room; otherwise the row's home, without source-ref copies.

    Only row-derived candidates enter the shared membership rule. Retained origins, the quoting
    task and the reference's old chat label cannot supply a home. Unreadable authority raises.
    """
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.project_dialogue import bound_room_chat, room_membership

    written = _row_chat_id(row)
    def belongs(chat, refs):
        return room_membership(chat, project_ids, refs, rooms)(written, row)

    if (thread_id == 1 or thread_id in project_ids) and belongs(thread_id, source_refs):
        home = thread_id
    else:
        work = bound_room_chat(rooms, row)
        homes = [chat for chat in {1, written, work} if (chat == 1 or chat in project_ids) and belongs(chat, [])]
        if len(homes) > 1 and work in homes:  # work speech shown where it was written too: its work's room is home,
            homes = [1 if private_main_row(dict(row)) else work]  # private contact's is Main, its address
        if len(homes) != 1:
            return {"state": "ambiguous" if homes else "unavailable"}
        home = homes[0]
    # Every room's identity, then only the home's routing. Reuse a lent read where available.
    if home != 1 and reserved_project_for_chat(root, home, rows=rooms.home_reservations(home)).get("lifecycle") != "active":
        return {"state": "unavailable"}
    return {"state": "found" if home == thread_id else "moved", "chat_id": home}


def answered_question(row, typed=None) -> tuple | None:
    """``(asker, quiz id)`` of the question an answer of my human's answered, as the host recorded it, never read from
    words: a late answer's ``late_answer``, a recorded answer row's own card, else, for an opening whose row is gone,
    its binding's retained card fact (``typed``: ``source_input``). None for any other row."""
    from ouroboros.owner_quiz import late_answer_ref
    from ouroboros.owner_relay import quotable_owner_row

    row = row or {}
    late = late_answer_ref(row.get("late_answer")) if row.get("direction") == "in" else None
    if late:
        return late["task_id"], late["quiz_id"]
    typed = typed if isinstance(typed, dict) and not row else {}
    key = ((str(row.get("task_id") or ""), str(row["quiz"].get("quiz_id") or ""))
           if row.get("type") == "quiz_answer" and quotable_owner_row(row) else
           (str(typed.get("source_task_id") or ""), str(typed.get("quiz_id") or "")))
    return key if all(key) else None


def question_quote(root, chat_id, row, cache=None, *, typed=None) -> dict:
    """The quote of the question an answer of my human's answered (``answered_question``), for room ``chat_id``
    showing that answer as its own bubble; ``{}`` when anything it rests on is unknown, the answer staying readable.

    Built when shown, never stored, so rows saved before it get it and no reader of stored rows (room evidence,
    recall, a model's context) sees it: an owner Reply's reference to the card (``reference_from_row``), its preview
    the question's first line alone, never its files, marked ``derived_question``. Showing and placing are separate
    facts, each decided by the authority the quote's press reads (``_strict_room``, once per ``cache``, a read's):
    this room must be the owner's (Main, a Project) and show the answer (``room_membership``; an opening whose row
    is gone, by the binding that projects it here), and the question's home must be an available room of his
    (``history_row_destination``): here, the ordinary quote; elsewhere ``room_label`` names it."""
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.room_membership import room_membership

    cache = {} if cache is None else cache
    asked = answered_question(row, typed)
    facts = _strict_room(root, chat_id, cache) if asked and root else None
    if facts is None or not (chat_id == 1 or chat_id in facts[0]):
        return {}
    key = ("question", *asked, chat_id)
    try:
        if row and not room_membership(chat_id, *facts)(_row_chat_id(row), row):
            return {}
        if key not in cache:
            cache[key] = _question_quote(root, chat_id, *asked, facts, cache)
    except (OSError, ValueError, TypeError, KeyError, StoreError):
        cache[key] = {}
    return dict(cache[key])


def _strict_room(root, chat_id, cache, *, strict_transient=False):
    """``(project ids, source refs, rooms)`` of room ``chat_id`` as the quote's press reads them (the exact read's
    strict authority, ``gateway.history._project_history_context``), read once per ``cache``: the registry once, lent
    to the room rule and to the homes it checks; None while that authority cannot be read. The refs are the room
    rule's deferred read (``room_membership``): a Project's origins, only for an owner row nothing else places there."""
    if ("strict_room", chat_id) not in cache:
        from ouroboros.project_admission import reserved_rooms
        from ouroboros.project_dialogue import source_refs_for_project
        from ouroboros.projects_registry import RoomResolver

        try:
            rows = reserved_rooms(root)
            rooms = RoomResolver(root, strict=True, reserved={row["id"]: row for row in rows})
            refs = functools.cache(lambda: source_refs_for_project(root, chat_id, bindings=rooms.bindings))
            cache[("strict_room", chat_id)] = {row["chat_id"] for row in rows}, refs, rooms
        except (OSError, ValueError, TypeError, KeyError, StoreError) as exc:
            if strict_transient and isinstance(exc, (StoreBusy, StoreMigrating)):
                raise
            cache[("strict_room", chat_id)] = None
    return cache[("strict_room", chat_id)]


def _question_quote(root, chat_id, asker: str, quiz_id: str, facts, cache) -> dict:
    from ouroboros.project_facts import project_display_name

    entry = published_question(root, asker, quiz_id, cache)
    where = history_row_destination(root, entry.row, chat_id, *facts) if entry is not None else {"state": "absent"}
    if where["state"] not in {"found", "moved"}:
        return {}  # nowhere to open it
    lines = drawn_words(entry.row.get("text")).splitlines()
    title = next((" ".join(line.split()) for line in lines if line.strip()), "")
    if not title:
        return {}  # no words to show: no "Attachment" stands in for a question's title
    project = next((row for row in facts[2].reserved.values() if row["chat_id"] == where["chat_id"]), {})
    if where["state"] == "found":
        room = {}
    elif where["chat_id"] == 1:
        room = {"room_label": "Main", "room_label_kind": "main"}
    elif display := project_display_name(project.get("name"), project.get("id")):
        room = {"room_label": display}
    else:
        room = {"room_label": "Project", "room_label_kind": "project"}
    reference = reference_from_row(entry.row, root, shown=title)  # the one reading of the card
    for key in ("chars", "attachment_failures"):  # the title alone: the whole card's length and files are not its
        reference.pop(key, None)
    return {**reference, **_preview(title), "derived_question": True, **room}


def origin_projection(root, ref, chat_id=None, cache=None, *, typed=None):
    """A projected origin keeps its real source address, never hashes view fields. Shown in Project ``chat_id``, an
    opening that answered a question quotes it (``question_quote``, with the read's ``cache``): by its own row's
    record, or, that row gone, by its binding's retained card fact (``typed``: ``source_input``)."""
    from ouroboros.project_dialogue import resolve_owner_message_source
    from ouroboros.room_membership import binding_origin_allowed

    try:
        row = resolve_owner_message_source(root, ref)
    except StoreError:
        return {}
    if row and not binding_origin_allowed(ref["chat_id"], row):
        return {}
    fields = projection_fields(row, root) if row else {}
    if chat_id is not None and not fields.get("reply_to") and (
            quote := question_quote(root, chat_id, row, cache, typed=typed)):
        fields["reply_to"] = quote
    return fields
