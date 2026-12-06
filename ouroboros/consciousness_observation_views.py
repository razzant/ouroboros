"""Source-bound event views for the own clock; no event, task or control is changed."""

from __future__ import annotations

import json
import re
from collections import Counter

from ouroboros.chat_chain import context_address


INTERRUPTED_PROJECT_TURN = "interrupted_project_turn"


def _record(value):
    return value if isinstance(value, dict) else {}


class ProjectMoveUnreadable(Exception):
    """A conversation root ended technically, but its project binding could not be read: a move is unknown."""


def _technical_cause(result):
    """A recorded technical end, not an intentional finish or another actor's cancel. A completed row can still
    end on an execution-limit rail or on a hard limit with an extracted best-effort answer."""
    from ouroboros.outcomes import (EXECUTION_BEST_EFFORT, EXECUTION_INFRA_FAILED,
                                    WARN_DELEGATED_CUSTODY_UNRECONCILED, normalize_outcome_axes, recorded_cause)
    from ouroboros.owner_continue import (EXECUTION_LIMIT_RAILS, HARD_LIMIT_REASON_CODES, TECHNICAL_CANCEL_SOURCES,
                                          TECHNICAL_REASON_CODES)

    origin = _record(result.get("cancel_origin"))
    source, shutdown = str(origin.get("source") or ""), origin.get("reason") == "server_shutdown"
    if source or shutdown:  # a cancel's cause is its origin: my human's or a peer's stop is no technical end
        return (source or "server_shutdown") if source in TECHNICAL_CANCEL_SOURCES or (shutdown and not source) else ""
    reason = recorded_cause(result)
    typed = _record(_record(result.get("outcome_axes")).get("execution"))
    if result.get("status") == "completed":
        hard_partial = (reason in HARD_LIMIT_REASON_CODES and typed.get("status") == EXECUTION_BEST_EFFORT
                        and typed.get("reason_code") == reason)
        return reason if reason in EXECUTION_LIMIT_RAILS or hard_partial else ""
    if reason in TECHNICAL_REASON_CODES | HARD_LIMIT_REASON_CODES:
        return reason
    if _record(normalize_outcome_axes(result).get("execution")).get("status") == EXECUTION_INFRA_FAILED:
        code = str(typed.get("reason_code") or "")
        return reason or (code if code != WARN_DELEGATED_CUSTODY_UNRECONCILED else "") or "cause not recorded"
    return ""


def interrupted_project_turn(root, task_id, result, projects, when):
    """The technical end of a conversation's root, my human's turn or a Presence one (a place focus is one), that a
    recorded move took into a project: its binding's ``placement_admission`` for that same project
    (``project_placement``), which a room's own admission bind never writes. The placement decides, whatever carried
    the attempt; never an own-clock wake, a live call or an unmoved turn. Raises ``ProjectMoveUnreadable`` only for
    such an end whose binding cannot be read."""
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.consciousness_standing import continue_offer_words
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.owner_continue import offer_view
    from ouroboros.projects_registry import project_binding_for_task, task_presentation_name
    from ouroboros.task_carrier import EXECUTOR_INLINE_CALL, carrier_executor, conversation_origin

    meta = _record(result.get("metadata"))
    # A focus turn is a consciousness turn too (``wake_cause`` focus): origin alone does not make it the own clock's.
    if not (result.get("_is_direct_chat") or is_presence_task(result) or conversation_origin(result)) \
            or is_own_clock_wake(meta):
        return ""
    # A live call keeps its own interruption contract (``presence_carrier.moved_text_turn``).
    if (result.get("parent_task_id") or str(result.get("root_task_id") or task_id) != task_id
            or meta.get("execution_transport") is not None or carrier_executor(result) == EXECUTOR_INLINE_CALL):
        return ""
    cause = _technical_cause(result)
    if not cause:
        return ""
    try:
        binding = project_binding_for_task(root, task_id, strict=True) or {}
    except Exception as exc:  # unreadable is not evidence either way: the caller names the gap and asks again
        raise ProjectMoveUnreadable(type(exc).__name__) from exc
    project, placement = binding.get("project_id"), _record(binding.get("placement_admission"))
    if not project or binding.get("origin_bound") or placement.get("project_id") != project:
        return ""

    continuing = continue_offer_words(offer_view({**result, "metadata": meta}, task_id) or {})
    place = _place_reply(root, result, task_id)
    title = task_presentation_name(result, fallback="name not recorded")
    # JSON quoting retains the title and project without letting either break the host's one line.
    title, name = (json.dumps(str(text), ensure_ascii=False) for text in (title, projects.get(project, project)))
    summary = result.get("wake_summary")
    authored = f"author's summary {json.dumps(summary, ensure_ascii=False)}; " if isinstance(summary, str) and summary else ""
    destination = binding.get("project_chat_id")
    admitted = _record(placement.get("project")).get("chat_id")
    delivery = _answer_delivery(root, result, destination if admitted is None or admitted == destination else None)
    return (f"- Interrupted project work {title} ({task_id}) in {name}, {when}: {cause}; "
            f"project room answer {delivery}; {place + '; ' if place else ''}{continuing}; "
            f"{authored}get_task_result(task_id={task_id!r})")


def _answer_delivery(root, result, destination):
    """The final answer at its local destination, the project room the move bound (``current_answer_delivery``).
    Stop/host notices and generic tool effects are not this answer; given-up automatic attempts prove no absence."""
    from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL
    from ouroboros.terminal_projection import current_answer_delivery

    # Recovery preserves the producer stamp. A host salvage can have a delivered `final:` receipt too,
    # but that is a System notice. Never substitute the task's original chat for a missing project address.
    words = result.get("result")
    if (type(destination) is not int or destination <= 1 or result.get("wake_silent")
            or result.get("terminal_origin") != TERMINAL_ORIGIN_MODEL_FINAL or not isinstance(words, str) or not words):
        return "unknown"
    # The projection also understands cancellation notices, which are not model answers.
    answer = {key: value for key, value in result.items() if key != "cancel_receipt"}
    delivery = current_answer_delivery(root, answer, destination_chat_id=destination)
    if delivery.get("scope") == "task":
        return "unknown"
    state = delivery.get("state")
    return {"delivered": "confirmed", "exhausted": "unconfirmed (automatic attempts given up)",
            "owed": "pending"}.get(state, "unknown")


def _place_reply(root, result, task_id):
    """A Presence turn's own result for its place conversation, apart from the project room's answer: its recorded
    outcome, the typed facts kept for it (``presence_recovery.retained_turn_facts``: its owed work, an unknown
    outcome), then its recorded final words' delivery (``_bound_delivery``). No words, event or recipient is printed.
    ``""`` for a turn with no place."""
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.presence_recovery import retained_turn_facts
    from ouroboros.presence_runner import _terminal_refusal, presence_result_from_stored

    if not is_presence_task(result):
        return ""
    meta, facts = _record(result.get("metadata")), retained_turn_facts(result, task_id)
    line = f"place reply outcome {meta.get('presence_outcome') or 'not recorded'}"
    if facts.get("work_ref"):
        line += f", work {facts['work_ref']}"
    if "uncertainty" in facts:
        details = ", ".join(f"{key} {value}" for key, value in facts["uncertainty"].items())
        line += ", outcome unknown" + (f" ({details})" if details else "")
    retained = meta.get("presence_result_text", result.get("result"))
    if meta.get("presence_outcome") in ("silent", "tool_delivered") or retained == "":
        return line + "; no final words"
    if isinstance(retained, str) and not _terminal_refusal(result):
        # Read the producer's retained reply without applying today's transport hold or sending anything.
        words = presence_result_from_stored(result, task_id).text
        return line + ("; final words " + _bound_delivery(root, result, task_id, words) if words
                       else "; no final words selected")
    return line + "; final words unknown"


def _bound_delivery(root, result, task_id, words):
    """A linked peer's indexed automatic receipt for this precise terminal output and recipient. A generic v1
    receipt has no output identity; the sender's legacy task-only letter key is not proof of this selection. The
    place is the snapshot the turn kept at admission (``presence_runner._build_task``), not today's registry: a
    Disconnect removes the place from configuration, never the receipts its link already recorded."""
    from ouroboros import peer_links, peer_replies
    from ouroboros.places import PlaceError, _decode
    from ouroboros.presence_runner import _terminal_refusal

    try:
        presence = _record(_record(result.get("metadata")).get("presence"))
        event = _record(presence.get("event"))
        source, place_id = event.get("source_event_id"), presence.get("place_id")
        if (presence.get("delivery_reporting_version") != 1 or presence.get("transport_skill") != peer_links.CONNECTOR
                or not source or not place_id or _terminal_refusal(result)):
            return "unconfirmed"
        try:
            place = _decode(_record(presence.get("place")))
        except PlaceError:  # no kept snapshot, or one this body cannot read: no address to read receipts at
            return "unconfirmed"
        if (place.place_id != str(place_id) or place.connector != peer_links.CONNECTOR or place.thread_id
                or (event.get("provider"), event.get("account_id"), event.get("conversation_id"), event.get("thread_id") or "")
                != (place.provider, place.account_id, place.conversation_id, "")):
            return "unconfirmed"
        status, view = peer_replies._producer_view(root, result, task_id)
        ref = view.get("output_ref")
        if (status != 200 or view.get("task_id") != task_id or view.get("outcome") not in {"message", "deferred"}
                or view.get("text") != words or not ref):
            return "unconfirmed"
        reply_to = peer_replies._automatic_reply_target(result, event, peer_replies._handoff(root, result, place))
        letter = peer_replies.message_letter_id(place.conversation_id, ref)
        origin = {"kind": "automatic", "task_id": task_id, "source_event_id": source}
        states = {receipt.get("state") for receipt in peer_replies._recorded_receipts(
            root, place.conversation_id, place.account_id, letter)
            if receipt.get("text") == words and receipt.get("origin") == origin
            and receipt.get("provider") == peer_links.CONNECTOR and receipt.get("thread_id") == ""
            and (_record(receipt.get("message")).get("reply_to") or "") == reply_to}
    except Exception:  # an unreadable place or receipt store proves nothing either way
        return "unknown (unreadable)"
    return ("delivered (its own receipt)" if "delivered" in states else
            "unconfirmed (its receipt uncertain)" if "uncertain" in states else
            "refused (its own receipt)" if "failed" in states else
            "provider accepted (its own receipt)" if "accepted" in states else "unconfirmed")


def _reader(row):
    # These bytes are already a canonical chat row of this wake's own store; do not reconstruct a
    # provider URL or follow one. An absent room/time must not turn into a guessed Main address.
    if type(row.get("chat_id")) is not int or not row.get("ts"):
        return ""
    return "memory_read(source_ref=" + json.dumps(context_address(row), separators=(",", ":")) + ")"


def _telegram_key(row, message_id):
    transport = _record(row.get("transport"))
    if row.get("source") != "presence:telegram" or transport.get("provider") != "telegram":
        return None
    account, room, thread = (transport.get(key) for key in ("account_id", "conversation_id", "thread_id"))
    if not (isinstance(account, str) and account.isdecimal() and isinstance(room, str) and room.lstrip("-").isdecimal()
            and isinstance(thread, str) and (not thread or thread.isdecimal()) and type(row.get("chat_id")) is int
            and type(message_id) is int and message_id > 0):
        return None
    return row["chat_id"], account, room, thread, message_id


def _telegram_row(row):
    transport = _record(row.get("transport"))
    message = _record(transport.get("message"))
    return _telegram_key(row, message.get("message_id")), _record(transport.get("actor")), message


# The fields of ``telegram_bot.events._reply_context`` (its copy of a replied-to message) this view compares with the
# row it already lists. That copy carries no edit date: an edit is known only as another arrival in this interval. A
# copy with any other field (a caption, media, a forward, a sender chat) is unproved and stays whole.
_REPLY_COMPARED = frozenset({"message_id", "message_thread_id", "date", "from", "chat", "text", "entities"})


class WakeMessageViews:
    """Only this observation's full form can use a parent it really lists. No lookback or global dedup index."""

    def __init__(self, rows):
        # An edit of the message seen anywhere in this interval is another arrival of it: no revision is chosen.
        self.versions = Counter(key for _, row in rows if row.get("source") == "presence:telegram"
                                and row.get("direction") == "in" and (key := _telegram_row(row)[0]))
        self.shown = {}

    def presentation(self, row):
        key, actor, message = _telegram_row(row)
        if key:
            parent = self._parent_reader(row, message)
            if (self.versions[key] == 1 and message.get("event_kind") == "message"
                    and not any(message.get(field) for field in ("attachments", "non_text", "forward_origin",
                                                                  "media_group_id"))
                    and actor.get("is_bot") is False and not actor.get("sender_chat")
                    and str(actor.get("platform_actor_id")) != key[1]):
                self.shown[key] = (row, actor, message)
            return {"parent_reader": parent} if parent else {}
        body = _machine_view(row)
        return {"place_body": body} if body is not None else {}

    def _parent_reader(self, row, message):
        reply = _record(message.get("reply_to_message"))
        key = _telegram_key(row, reply.get("message_id"))
        if key not in self.shown or message.get("reply_to_message_id") != key[-1]:
            return ""
        parent, actor, sent = self.shown[key]
        author = _record(reply.get("from"))
        # Every copied field agrees: provider identity, author, original date, the exact complete plain words and
        # their entities.
        if (not set(reply) <= _REPLY_COMPARED
                or str(_record(reply.get("chat")).get("id")) != key[2]
                or (key[3] and str(reply.get("message_thread_id")) != key[3])
                or author.get("is_bot") is not False or type(author.get("id")) is not int
                or str(author["id"]) != str(actor.get("platform_actor_id"))
                or type(reply.get("date")) is not int or reply["date"] != sent.get("sent_at_epoch")
                or not isinstance(reply.get("text"), str) or not reply["text"].strip() or reply["text"] != parent.get("text")
                or reply.get("entities", []) != sent.get("entities", [])):
            return ""
        return _reader(parent)


_RED_MARKER = "<!-- post-merge-red "  # machine record of scripts/post_merge_routing.py's issue_body
_RED_BULLET = re.compile(r"- `([^`\r\n]+)`(?: .*|: .*)?")
_UNPROVED_WRAPPER = re.compile(r"<|-->|^ {0,3}(?:```|~~~)", re.M)


def _bullet_ids_masked(text: str) -> str:
    """`text` with the backticked ID of each recognized bullet masked: `issue_body` writes every test ID inside
    one code span, whose content renders as words and hides nothing, so a `<` there is a literal of the ID
    itself. A `<` outside those spans — prose, a bullet's trailing note, an unrecognized line — and every
    comment close and fence stay for the wrapper scan to refuse."""
    masked = []
    for line in text.split("\n"):
        bullet = _RED_BULLET.fullmatch(line)
        masked.append(line if bullet is None
                      else f"{line[:bullet.start(1)]}{'_' * (bullet.end(1) - bullet.start(1))}{line[bullet.end(1):]}")
    return "\n".join(masked)


def _machine_json(value):
    """``post_merge_routing.machine_block``'s own JSON: sorted keys, default separators, ``>`` escaped."""
    return json.dumps(value, sort_keys=True).replace(">", "\\u003e")


def _machine_view(row):
    """Remove just the ordered `ids` value when the same words' own visible list already says it: the known payload of
    ``post_merge_routing.issue_body`` in an issue a bot opened, in its first observed words or a later revision of
    them. Compare the connector's captured sending identity with the original bot and any known editor, not its
    opaque connection account. A missing editor does not stand for the original author."""
    transport = _record(row.get("transport"))
    actor, message = (_record(transport.get(field)) for field in ("actor", "message"))
    original = _record(message.get("original_author"))
    raw = _record(message.get("raw"))
    body, title, text = raw.get("body"), raw.get("title") or "", row.get("text")
    account = transport.get("account_id")
    sends_as_id = _record(_record(transport.get("identity")).get("sends_as")).get("id")
    original_id = original.get("platform_actor_id")
    if (row.get("source") != "presence:github" or transport.get("provider") != "github"
            or message.get("kind") != "issue" or message.get("action") not in ("observed", "edited")
            or original.get("is_bot") is not True or not isinstance(account, str) or not account
            or not all(isinstance(ident, str) and ident.isascii() and ident.isdecimal() and not ident.startswith("0")
                       for ident in (sends_as_id, original_id))
            or sends_as_id in (original_id, str(actor.get("platform_actor_id") or actor.get("id") or ""))
            or not isinstance(title, str) or not isinstance(body, str)
            or text != (title + "\n\n" if title else "") + body or body.count(_RED_MARKER) != 1):
        return None
    before, marker, rest = body.rpartition("\n\n" + _RED_MARKER)
    encoded, end, tail = rest.partition(" -->")
    # A comment, raw HTML or a fence before the record can hide or wrap the list: no renderer here proves it
    # shown. A bullet the producer's own form writes proves its ID's code span literal, so a `<` inside that
    # span is part of the ID (masked for the scan); anything else unproved still refuses the whole view.
    if not marker or not end or tail not in ("", "\n") or _UNPROVED_WRAPPER.search(_bullet_ids_masked(before)):
        return None
    try:
        record = json.loads(encoded)
        # Only the writer's exact bytes: then writing the rest again changes nothing but the removed member (no
        # duplicate key, reordering, spacing, escape or number spelling of another writer is rewritten).
        if not isinstance(record, dict) or _machine_json(record) != encoded:
            return None
        ids = record.get("ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item for item in ids):
            return None
        # Match complete paragraphs of bullets, not presence of identifiers anywhere in prose. The
        # visible sequence must match order and multiplicity, including when a producer repeats a test.
        matches = 0
        for paragraph in before.split("\n\n"):
            bullets = [_RED_BULLET.fullmatch(line) for line in paragraph.split("\n")]
            if len(bullets) == len(ids) and all(bullets) and [item[1] for item in bullets] == ids:
                matches += 1
        if matches != 1 or not (reader := _reader(row)):
            return None
        # Every other machine field stays as written; the original row keeps the whole block.
        del record["ids"]
        remaining = _machine_json(record)
    except (ValueError, RecursionError):
        return None
    prefix = title + "\n\n" if title else ""
    view = (f"{prefix}{before}{marker}{remaining}{end}{tail}\n"
            f"[Wake observation: this machine block's `ids` repeats the visible list in order; whole block: {reader}]")
    return view if len(view) < len(text) else None  # a short list is cheaper than its reader
