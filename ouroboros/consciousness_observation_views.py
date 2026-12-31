"""Source-bound event views for the own clock; no event, task or control is changed."""

from __future__ import annotations

import json
import re
from collections import Counter

from ouroboros.chat_chain import context_address
from ouroboros.projects_registry import RoomResolver
from ouroboros.task_carrier import ADMITTED_OPENING_REF

INTERRUPTED_PROJECT_TURN = "interrupted_project_turn"
INTERRUPTED_MAIN_TURN = "interrupted_main_turn"
# The one-time interruption kinds every wake form keeps whole: each one's heading and the start of each of its lines.
INTERRUPTION_KINDS = ((INTERRUPTED_PROJECT_TURN, "Project work from conversations that ended technically",
                       "- Interrupted project work "),
                      (INTERRUPTED_MAIN_TURN, "My human's Main turns that ended technically", "- Interrupted Main turn "))


def _record(value):
    return value if isinstance(value, dict) else {}


def _fields(raw, names):
    """Only named scalar facts cross into Safety, never a connector envelope or history window."""
    return {k: raw[k] for k in names.split() if isinstance(raw.get(k), (int, float, str)) and raw[k] != ""}


def _message_facts(message, *, event_text=None):
    if not message:
        return {}
    from ouroboros.place_intake import observed_change
    from ouroboros.presence_message_facts import STAGED, _connector_files, deletes, rewrites

    facts = _fields(message, "message_id text caption title previous_source_event_id sent_at edited_at edit_date "
                             "media_group_id is_automatic_forward")
    # A connector may first see a post after its edit. Only a typed change names a revision.
    if observed_change(message) or rewrites(message, dated=False):
        facts["revision"] = True
        facts.update(_fields(message, "event_kind subtype"))
        if deletes(message):
            facts["deleted"] = True
    if "media_group_id" in facts and type(message.get("media_group_position")) is int:
        facts["media_group_position"] = message["media_group_position"]
    for field in ("from", "sender_chat", "actor", "original_author"):
        if who := _fields(_record(message.get(field)), "id username first_name last_name title display_name name "
                                                       "platform_actor_id kind is_bot"):
            facts[field] = who
    if items := [[_fields(item, "kind").get("kind") or "content", item["description"]]
                 for item in message.get("non_text") or ()
                 if isinstance(_record(item).get("description"), str) and item["description"]]:
        facts["non_text"] = items
    for item in _connector_files(message).get("attachments", ()):
        group = "attachments" if item["status"] == STAGED else "unreceived"
        facts.setdefault(group, []).append(_fields(item, "name type size status reason"))
    for key, field in (("entities", "text"), ("caption_entities", "caption")):
        # Both live entity lists index event.text (CREATING_SKILLS). Only a
        # copied parent has separate coordinate systems for text and caption.
        source = "reply." + field if event_text is None else "event.text"
        if event_text is not None and message.get(field) == event_text:
            facts.pop(field, None)
        entries = message.get(key)
        for item in entries if isinstance(entries, list) else ():
            if isinstance(url := _record(item).get("url"), str) and url:
                facts.setdefault("links", []).append({"source": source, "url": url, **_fields(item, "offset length")})
    if origin := message.get("forward_origin"):
        facts["forwarded"] = origin if isinstance(origin, str) else {
            **_fields(_record(origin), "type sender_user_name author_signature message_id date"),
            **{k: _fields(_record(origin[k]), "id username first_name last_name title platform attribution")
               for k in ("sender_user", "sender_chat", "chat") if _record(origin).get(k)}}
    return facts


def _arrival(row, event, text, author, *, owner=False):
    from ouroboros.dialogue_provenance import MACHINE_ORIGIN, reaction_fact
    from ouroboros.place_arrivals import _id
    from ouroboros.places import row_place_id
    from ouroboros.presence_message_facts import posted_via_app, sent_by_program

    actor, message = _record(event.get("actor")), _record(event.get("message"))
    facts = _message_facts(message, event_text=text)
    ident = _id(facts.pop("message_id", None))
    reply = _message_facts(_record(message.get("reply_to_message")))
    embedded = _id(reply.get("message_id"))
    target = _id(message.get("reply_to_message_id")) or embedded
    if reply:
        facts["reply"] = reply
    if embedded and target != embedded:
        facts["reply_gap"] = "embedded message and reply target disagree"
    elif "reply_to_message" in message and not any(reply.get(k) for k in (
            "text", "caption", "non_text", "attachments", "unreceived")):
        facts["reply_gap"] = "no embedded message content"
    if quote := _fields(_record(message.get("quote")), "text position"):
        facts["quote"] = quote
    if reaction := reaction_fact(message):
        facts["reaction"] = {**_fields(reaction, "change"), "target": _fields(_record(reaction.get("target")),
            "message_id resolution"), **{k: [_fields(_record(v), "type value count") for v in reaction[k]]
                                        for k in ("old", "new", "counts") if isinstance(reaction.get(k), list)}}
    route = [str(event.get(k) or "") for k in ("provider", "account_id", "conversation_id", "thread_id")]
    place = row_place_id(row) or str(event.get("place_id") or "")
    # A retained observation carries its own event, independently of the row announcing it.
    source = {"transport": event}
    if posted_via_app(source):
        facts["posted_via_app"] = True
    who = _fields(actor, "platform_actor_id id display_name name username label kind origin authenticated is_bot")
    machine = (sent_by_program(source) or who.get("kind") in {"machine", "agent", "bot", "ouroboros"}
               or actor.get("origin") == MACHINE_ORIGIN or _record(message.get("from")).get("is_bot")
               or message.get("via_bot") or author.get("kind") in {"agent", "ouroboros"})
    if machine:
        facts["program"] = True
    if label := author and (row.get("sender_label") or (not event and author.get("label"))):
        who.setdefault("display_name", label)
    if author.get("kind") in {"agent", "ouroboros"}:
        who["via"] = author["kind"]
    # The editor may be my human even when the connector cannot attribute the body to them.
    # owner_speech already excludes forward_origin. A deletion can repeat the old words.
    if facts.get("revision"):
        original = facts.get("original_author", {})
        actor_id = _id(actor.get("platform_actor_id") or actor.get("id"))
        if ("original_author" in message and (original.get("is_bot") or
                _id(original.get("platform_actor_id") or original.get("id")) != actor_id)):
            facts["original_author_unconfirmed"] = True
        owner = owner and bool(text) and not (facts.get("deleted") or facts.get("original_author_unconfirmed"))
    return {"route": route, "place": place, "id": ident, "reply_id": target, "author": who,
            "text": text, "facts": facts, "room": row.get("chat_id"),
            "owner": bool(owner and not machine and actor.get("authenticated") is not False)}


def _card_press(row, arrival):
    """Only an embedded receipt can separate entered words from the card author's proposals."""
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, OWNER_CARD_INPUT, OWNER_PRESS, living_card_input

    reading = living_card_input(row, embedded_only=True)
    source = reading.get("source", OWNER_CARD_INPUT)
    target = reading.get("reply_to", {})
    card = {"source": source, **_fields(reading, ANSWER_ACCEPTED_AT),
            **_fields(target, "address author text pressed_label form")}
    if not reading:
        card.update(_fields(_record(row.get("card_press")), "card_id task_id"))
        card.update(status="submission unavailable", display=arrival["text"])
    elif source == OWNER_CARD_INPUT:
        card["status"] = "independently entered fields unknown"
    if "submitted_values" in target:
        # The mask walks values only. User-defined field names must never be object keys.
        card["submitted_values"] = list(target["submitted_values"].items())
    if "entered_fields" in target:
        card["entered_fields"] = target["entered_fields"]
    arrival["facts"]["card_press"] = card
    arrival["text"] = reading["content"] if source == "owner_mailbox" else ""
    arrival["owner"] = arrival["owner"] and source in ("owner_mailbox", OWNER_PRESS)


def _dialogue_event(kind, row, accounts, speech):
    from ouroboros.card_store import is_card_press
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_uploads import answer_files, web_attachment_caption
    from ouroboros.dialogue_provenance import agent_note_text, owner_speech, program_source, row_author, row_provenance
    from ouroboros.owner_source import SPEECH
    from ouroboros.presence_call import call_utterance
    from ouroboros.presence_message_facts import staged_attachment_facts

    author = row_author(row, owner_accounts=accounts)
    event = _record(row.get("transport"))
    place = row_provenance(row) == "place"
    owner = kind == "owner_message" and owner_speech(row, author) and (not place or bool(event.get("provider")))
    program = program_source(row)
    text = row.get("text") or ""
    if program in {"agent_note", "late_result"}:
        text = "" if program == "late_result" else agent_note_text(row)
        event = {}
    elif place and call_utterance(row):
        speech = "call_participant"
        event = {**event, "message": {}}  # the opening's message and files belong only to the opening
        owner = False
    elif not place:
        text = "" if row.get("text_placeholder") else web_attachment_caption(row)
    arrival = _arrival(row, event, text, author, owner=owner)
    arrival["place_row"] = place  # The host stamp survives masking. Owner bridges also name providers.
    facts = arrival["facts"]
    if speech or program == "late_result":
        address = format_address(row_address(row)) if type(row.get("chat_id")) is int and row.get("ts") else ""
        if speech:
            call = {"source": speech, "address": address, "status": SPEECH.get(speech, "participant speech")}
            if version := _fields(_record(row.get("version_of")), "address version"):
                call["version_of"] = version
            facts["live_call"] = call
        else:
            facts["late_result"] = {"address": address}
        return arrival
    if place:
        # A predecessor names this event, even when the provider gave the message no number.
        source = (row.get("client_message_id") or _record(row.get("presence_provenance")).get("source_event_id")
                  or event.get("source_event_id"))
        if isinstance(source, str) and source:
            facts["source_event_id"] = source
        if staged := staged_attachment_facts(row):
            staged.pop("manifest", None)  # retain the coverage gap without a path to the host manifest
            facts["staged_attachments"] = staged
        return arrival
    if not program and (row.get("card_press") or is_card_press(row.get("client_message_id"))):
        _card_press(row, arrival)
    if files := answer_files(row.get("attachments")):
        facts["attachments"] = files
    if reply := _record(row.get("reply_to")):
        # Main and Project store a reference. The snippet and any selected fragment are previews.
        target = _fields(reply, "address kind role quote_role program_source task_id quiz_id telegram_room_chat_id")
        target["status"] = "unresolved" if reply.get("unresolved") else "reference only"
        if failed := answer_files(reply.get("attachment_failures")):
            target["attachment_failures"] = failed
        facts["reply_to"] = target
    return arrival


def _notice_words(row):
    """A start's refusal names the work by a title cut from its request before masking: Safety reads the rest."""
    from ouroboros.host_notice import notice_of, phrase

    notice = notice_of(row)
    if "title" not in (values := _record(notice.get("values"))) or not notice.get("template"):
        return row.get("text") or ""
    return phrase(notice["code"], notice["template"], **{**values, "title": "Task"})[0]


def announcement_status(row, result, *, standalone=False):
    """Qualify a worker's preliminary report or a disagreement with the stored lifecycle."""
    announced, stored = row.get("status"), result.get("status")
    outcome = f", outcome {row['outcome']}" if row.get("outcome") else ""
    if standalone or (not result and row.get("outcome_final") is False):
        provisional = "provisional " if row.get("outcome_final") is False else ""
        return f"{provisional}announcement ({announced or 'status unknown'}{outcome})"
    if not announced or not stored or announced == stored:
        return ""
    return f"result {stored} (announcement {announced}{outcome})"


def separate_attempts(row, result):
    """A late announcement and a still-running attempt share only the task id."""
    from ouroboros.project_completion_facts import recorded_attempt

    old, current = recorded_attempt(row), recorded_attempt(result)
    if old is None or current is None or old == current:
        return None
    room = f" in room {row['chat_id']}" if type(row.get("chat_id")) is int else ""
    return (f"attempt {old} {announcement_status(row, {}, standalone=True)}{room}",
            f"current attempt {current} result {result.get('status') or 'unknown'}")


def safety_event(kind, row, result, *, fact, now, accounts, project=None):
    """Capture the inputs to the visible lines, *before* any preview, whitespace fold or embedded quote."""
    from ouroboros.consciousness_standing import _answered_card_line, _card_line, _closed_card_line, safety_project_label
    from ouroboros.owner_source import recognized_speech
    from ouroboros.presence_recovery import retained_turn_facts

    task = str((fact or row).get("task_id") or result.get("task_id") or "")
    meta = _record(result.get("metadata"))
    presence, focus = _record(meta.get("presence")), _record(meta.get("focus"))
    if kind in {"card_answer", "card_state"}:
        block = (fact or {}).get("block") or _record(row.get("quiz"))
        quiz = str((fact or block).get("quiz_id") or "?")
        if fact and kind == "card_state" and block.get("state") != "closed":
            from ouroboros.consciousness_standing import ago_text

            closed = f", closed {ago_text(now - fact['stamp'])}" if fact.get("stamp") is not None else ""
            return {"text": _card_line(task, quiz, block, now=now, owner_wait=result.get("owner_wait"),
                                       for_safety=True, closed=closed), "task": task}
        from ouroboros.answer_facts import pressed_index
        from ouroboros.chat_uploads import answer_files

        render = _answered_card_line if kind == "card_answer" else _closed_card_line
        answered = kind == "card_answer" and not block.get("secret_request")
        files = answer_files(block.get("attachments") or row.get("attachments")) if answered else []
        file_only = files and pressed_index(block) is None and not str(block.get("comment") or "").strip()
        return {"text": render(task, quiz, block, now=now, for_safety=True),
                "owner": answered, "task": task, **({"attachments": files, "file_only": file_only} if files else {})}
    if kind in {"history_import", "direct_turn"}:
        return {}
    speech = recognized_speech(row)
    if speech or kind in {"correspondent_message", "owner_message", "agent_note", "correspondent_reaction"}:
        return _dialogue_event(kind, row, accounts, speech)
    if kind in {"task_error", "host_notice"}:
        return {"text": _notice_words(row), "task": task, "room": row.get("chat_id")}
    interrupted = kind in (INTERRUPTED_MAIN_TURN, INTERRUPTED_PROJECT_TURN)
    if interrupted:
        result = _observed_turn(result)
    parts = separate_attempts(row, result) if not fact and kind in {"task_terminal", "direct_turn_summary"} else None
    if parts:
        row = {}  # Only the current attempt owns the summary, parent and route below.
    project_room = None
    hint = fact.get("project_announcement") if fact else row.get("project_id")
    if (project and (project.project_id or project.error)) or hint:
        project_room = safety_project_label((project.reservation or {}).get("chat_id") if project else None)
    if kind == "presence_observation" or isinstance(meta.get("presence_unknown_outcome"), dict):
        retained = kind == "presence_observation"
        event = _record(row.get("source_event") if retained else presence.get("event"))
        recovery = _record(row.get("presence_recovery")) if retained else retained_turn_facts(result, task)
        out = _arrival(row, event, (row.get("source_text") if retained else presence.get("observed_text")) or "", {})
        turn = _fields(recovery,
            "code turn_ref recorded_status reason_code source_event_id work_ref status_reconciled_from")
        if event.get("source_event_id"):
            turn.setdefault("source_event_id", event["source_event_id"])
        if not retained:
            # The announcement may be in a different room, or absent. The turn owns the event.
            out["room"] = result.get("chat_id")
            if project_room:
                turn["project"] = project_room
        out["facts"]["interrupted_presence"] = turn
        if parts:
            turn["attempts"] = "; ".join(parts)
        if unknown := recovery.get("uncertainty"):
            out["facts"]["uncertainty"] = (_fields(unknown, "source error_kind operation_id")
                                           if isinstance(unknown, dict) else str(unknown))
        out["place"] = out["place"] or str(focus.get("place_id") or presence.get("place_id") or "")
        if result.get("wake_summary"):
            out["facts"]["own_summary"] = result["wake_summary"]
        return out
    from ouroboros.consciousness_authority import FOCUS_ROUTE_FIELDS, FOCUS_TRANSPORT_KEY
    from ouroboros.dialogue_provenance import presence_provenance_from_task

    route = " ".join(FOCUS_ROUTE_FIELDS)
    origin = _fields(focus, route + " place_id source_event_id")
    origin.update(_fields(_record(meta.get(FOCUS_TRANSPORT_KEY) or focus.get("transport")), route))
    origin.update(_fields(presence_provenance_from_task(result) or _record(row.get("presence_provenance")),
                          route + " place_id source_event_id"))
    room = result.get("chat_id", None if interrupted else row.get("chat_id"))
    if room is not None:
        origin["room"] = room
    if project_room:
        origin["project"] = project_room
    if parent := result.get("parent_task_id") or row.get("parent_task_id"):
        origin["parent"] = parent
    origin.update(_fields(meta, "presence_outcome presence_work_ref"))
    if interrupted:
        origin["interruption"] = {"kind": kind, "cause": _technical_cause(result)}
    # Keep the work tuple's title slot empty. Even an explicit title or a Continue
    # can be clipped before masking. Its opening is not the author's report.
    if fact:
        # A worker can already record "completed" while its synthesis still reads "Working".
        status = fact.get("announced_outcome") or result["status"]
    elif parts:
        status = "; ".join(parts)
    else:
        status = announcement_status(row, result) or row.get("outcome") or result.get("status") or row.get("status")
    return {"task": task, "title": "", "status": status,
            "origin": origin, "text": result.get("wake_summary") or ""}


def _wake_receipts(chat_rows):
    """Only accepted or delivered parts already here. Mirror place_arrivals._OUT_ID on these decoded rows."""
    from ouroboros.place_arrivals import _id

    receipts = {}
    for _, row in chat_rows:
        if row.get("type") != "presence_delivery" or row.get("direction") != "out":
            continue
        event = _record(row.get("transport"))
        if _record(event.get("delivery")).get("state") not in {"accepted", "delivered"}:
            continue
        message = _record(event.get("message"))
        name, provider_id, target = (_id(message.get(k)) for k in ("message_id", "provider_message_id", "target_message_id"))
        if any(isinstance(message.get(k), str) for k in ("replacement_text", "replacement_caption")):
            name = target or name or provider_id
        elif isinstance(gesture := message.get("reaction"), dict):
            target = _id(_record(gesture.get("target")).get("message_id")) or target
            name = next((key for key in (provider_id, name) if key and key != target), "")
        else:
            name = name or provider_id
        if name:
            key = str(event.get("provider") or "").lower(), event.get("conversation_id")
            receipts.setdefault(key, {}).setdefault(name, []).append((event.get("account_id"), message, row.get("text")))
    return receipts


def _bot_turns(results):
    """A replay can settle under a new task id. Only the original event identity joins its facts."""
    from ouroboros.places import FACT_FROM_BOT

    bots = set()
    for result in results.values():
        meta = _record(result.get("metadata"))
        identity = meta.get("presence_event_identity")
        if isinstance(identity, str) and identity:
            facts = _record(_record(meta.get("presence")).get("event")).get("facts")
            if isinstance(facts, list) and FACT_FROM_BOT in facts:
                bots.add(identity)
    return bots


def link_wake_events(rows, events, chat_rows, heard, results):
    """Resolve versions and my own receipts in this window, before masking, independent of arrival order.

    As in place_arrivals, a message number can move between threads of one chat. A source event is
    a different namespace. A missing predecessor is a gap, never a bridge between two messages.
    """
    from ouroboros.place_arrivals import _about, _id, _receipt_names, receipt_authorship
    from ouroboros.places import FACT_FROM_BOT

    receipts, originals, chats = _wake_receipts(chat_rows), dict(chat_rows), {}
    bots = _bot_turns(results)
    for i, (_, row) in enumerate(rows):
        if "route" not in row or not all(row["route"][:3]) or "reaction" in row["facts"] or "live_call" in row["facts"]:
            continue
        facts = row["facts"]
        # The immutable arrival can predate the connector's from_bot fact. Its heard
        # decision belongs to this exact sequence number, never to a neighbouring row.
        if row.get("place_row") and not facts.get("posted_via_app"):
            seq = events[i][1]
            identity = originals[seq].get("presence_event_identity")
            declared = heard.get(seq, {}).get("facts")
            if (isinstance(declared, list) and FACT_FROM_BOT in declared
                    or isinstance(identity, str) and identity in bots):
                row["owner"] = False
                facts["program"] = True
        source = facts.get("source_event_id") or facts.get("interrupted_presence", {}).get("source_event_id")
        names = {(kind, name) for kind, name in (("message", row["id"]), ("event", _id(source))) if name}
        if names or facts.get("previous_source_event_id"):
            chats.setdefault(tuple(row["route"][:3]), {})[i] = (row, facts, names)
    for (provider, account, room), members in chats.items():
        by_name = {}
        posts = receipts.get((provider.lower(), room))
        for i, (_, _, names) in members.items():
            for key in names:
                by_name.setdefault(key, []).append(i)
        for i, (_, facts, names) in members.items():
            if previous := _id(facts.get("previous_source_event_id")):
                key = ("event", previous)
                if key not in by_name or i in by_name[key]:
                    facts["revision_gap"] = "predecessor not verified in this observation"
                else:
                    names.add(key)
                    by_name[key].append(i)
        seen = set()
        for i, (_, _, names) in members.items():
            if i in seen or not names:
                continue
            linked, aliases = _about(members, by_name, names)
            seen.update(linked)
            for index, (entry, details, _) in linked.items():
                if len(linked) > 1:
                    entry["versions"] = i
                if not posts or not entry["owner"]:
                    continue
                raw = originals[events[index][1]]
                if mark := receipt_authorship(provider.lower(), account, room, raw, _receipt_names(raw, aliases), posts):
                    entry["owner"] = False
                    if mark is True:
                        details["own_delivery"] = True
                    else:
                        details["authorship_gap"] = mark
            # An edit or a preview can omit the original post's forward, bot or echo marker.
            if any(not item["owner"] and not detail.get("revision") and "interrupted_presence" not in detail
                   for item, detail, _ in linked.values()):
                for item, detail, _ in linked.values():
                    if detail.get("revision") and item["owner"]:
                        item["owner"] = False
                        detail["original_author_unconfirmed"] = True


class TransitionUnreadable(Exception):
    """A task ended, but a fact deciding its line cannot be read now (``fact``: its project
    binding, whether a move took it; its opening row or the reservations deciding that row's rooms): unknown, never
    absent, so the accepting wake asks that one transition again (``consciousness_wake.observe_wake``); no task is
    retried."""

    def __init__(self, fact, cause):
        super().__init__(cause)
        self.fact = fact


def _technical_cause(result):
    """A recorded technical end, not an intentional finish or another actor's cancel. A completed row can still
    end on an execution-limit rail or on a hard limit with an extracted best-effort answer. An end my human's Stop or
    Wrap up or a required extension's hold decided (``task_finalization.ended_by``: before the body, on a provider
    wait their accepted Wrap up ended, or as an adopted answer's registration recorded it) is their decision or a
    hold, whatever execution axis it carries."""
    from ouroboros.outcomes import (EXECUTION_BEST_EFFORT, EXECUTION_INFRA_FAILED,
                                    WARN_DELEGATED_CUSTODY_UNRECONCILED, normalize_outcome_axes, recorded_cause)
    from ouroboros.owner_continue import (EXECUTION_LIMIT_RAILS, HARD_LIMIT_REASON_CODES, TECHNICAL_CANCEL_SOURCES,
                                          TECHNICAL_REASON_CODES)
    from ouroboros.task_finalization import ended_by

    origin = _record(result.get("cancel_origin"))
    source, shutdown = str(origin.get("source") or ""), origin.get("reason") == "server_shutdown"
    if source or shutdown:  # a cancel's cause is its origin: my human's or a peer's stop is no technical end
        return (source or "server_shutdown") if source in TECHNICAL_CANCEL_SOURCES or (shutdown and not source) else ""
    if ended_by(result):
        return ""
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
        if code and _record(_record(result.get("outcome_axes")).get("review")).get("trigger") == "before_task_start":
            return code  # a pre-start control's typed cause: the host's ceiling or deadline names itself
        return reason or (code if code != WARN_DELEGATED_CUSTODY_UNRECONCILED else "") or "cause not recorded"
    return ""


def _ended_root(result, task_id):
    """The technical end (``_technical_cause``) of a conversation's own root, my human's turn or a Presence one (a place
    focus is one); ``""`` for an own-clock wake, a child, a live call or any other end."""
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.dialogue_provenance import is_presence_task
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
    return _technical_cause(result)


def _registered_end(root, task_id, result, registry=None):
    """An answer adopted while the delivery registry itself was unreadable (``finalization_recovery.answer``
    ``unreadable``) recorded no decided end: this attempt's own registration, in the wake's one read of the registry
    (``registry``, a ``RegistryRead``), says whether my human's Stop or Wrap up or a hold ended it
    (``terminal_outbox.registered_answer``, exact attempt only). Still unreadable is a gap the wake asks again;
    nothing is bound, resent or continued."""
    recovery = _record(result.get("finalization_recovery"))
    if recovery.get("answer") != "unreadable" or recovery.get("ended_by") or type(recovery.get("attempt")) is not int:
        return False
    from ouroboros.terminal_outbox import registered_answer

    try:
        answer = registered_answer(root, task_id, attempt=recovery["attempt"], registry=registry or RegistryRead(root))
    except Exception as exc:
        raise TransitionUnreadable("delivery registry", type(exc).__name__) from exc
    if answer.get("basis") == "unreadable":
        raise TransitionUnreadable("delivery registry", "unreadable")
    return bool(answer.get("ended_by"))


def _binding(root, task_id, snapshot=None):
    from ouroboros.projects_registry import project_binding_for_task

    try:
        return project_binding_for_task(root, task_id, strict=True, bindings_snapshot=snapshot) or {}
    except Exception as exc:  # unreadable is not evidence either way: the caller names the gap and asks again
        raise TransitionUnreadable("project binding", type(exc).__name__) from exc


def _turn_facts(result, task_id):
    """The work's name, JSON-quoted so it cannot break the host's one line, its Continue offer as the card offers it
    (``offer_view``) and its author's already-saved summary."""
    from ouroboros.consciousness_standing import continue_offer_words
    from ouroboros.owner_continue import offer_view
    from ouroboros.projects_registry import task_presentation_name

    continuing = continue_offer_words(offer_view({**result, "metadata": _record(result.get("metadata"))}, task_id) or {})
    title = json.dumps(str(task_presentation_name(result, fallback="name not recorded")), ensure_ascii=False)
    summary = result.get("wake_summary")
    authored = f"author's summary {json.dumps(summary, ensure_ascii=False)}; " if isinstance(summary, str) and summary else ""
    return title, continuing, authored


def interrupted_turn(root, task_id, result, project, when, room_rule=None, registry=None):
    """``(kind, line)`` for a conversation root's technical end, ``("", "")`` for anything else: its cause, judged once
    on the observed turn (``_observed_turn`` only adds a direct turn's own facts), and its project binding, read once,
    decide for both moved Project work (``interrupted_project_turn``) and my human's unmoved Main turn
    (``interrupted_main_turn``), so a move between two reads never loses both lines; ``room_rule`` and ``registry``
    are the wake's one ``RoomRuleRead`` and ``RegistryRead``. Raises ``TransitionUnreadable`` when a fact deciding the
    line cannot be read now."""
    if not (cause := _ended_root(_observed_turn(result), task_id)) or _registered_end(root, task_id, result, registry):
        return "", ""
    binding = project.binding if project else _binding(root, task_id)
    name = project.name if project else binding.get("project_id")
    if line := interrupted_project_turn(root, task_id, result, name, when, binding, cause):
        return INTERRUPTED_PROJECT_TURN, line
    if line := interrupted_main_turn(root, task_id, result, when, binding, cause, room_rule):
        return INTERRUPTED_MAIN_TURN, line
    return "", ""


def interrupted_project_turn(root, task_id, result, name, when, binding, cause):
    """The technical end (``cause``) of a conversation's root that a recorded move took into a project: its
    ``binding``'s ``placement_admission`` for that same project (``project_placement``), which a room's own admission
    bind never writes. The placement decides, whatever carried the attempt; never an unmoved turn."""
    project, placement = binding.get("project_id"), _record(binding.get("placement_admission"))
    if not project or binding.get("origin_bound") or placement.get("project_id") != project:
        return ""

    title, continuing, authored = _turn_facts(result, task_id)
    place = _place_reply(root, result, task_id)
    name = json.dumps(name, ensure_ascii=False)
    destination = binding.get("project_chat_id")
    admitted = _record(placement.get("project")).get("chat_id")
    # Never the task's original chat for a missing or damaged project address: only a project room is this answer's.
    room = destination if type(destination) is int and destination > 1 and admitted in (None, destination) else None
    delivery = _answer_delivery(root, result, room)
    return (f"- Interrupted project work {title} ({task_id}) in {name}, {when}: {cause}; "
            f"project room answer {delivery}; {place + '; ' if place else ''}{continuing}; "
            f"{authored}get_task_result(task_id={task_id!r})")


def _observed_turn(result):
    """The turn as its record states it, or, for a direct turn whose worker never recorded its room (no direct-turn
    flag, or the flag with no chat: a refusal before its running row), the direct turn, room and opening identity its
    admitting owner row gives (``ADMITTED_OPENING_REF``); this view is never stored."""
    opening, flag = result.get(ADMITTED_OPENING_REF), result.get("_is_direct_chat")
    if flag is not None and (flag is not True or result.get("chat_id") is not None) or not isinstance(opening, dict) \
            or not opening:
        return result
    chat = result.get("chat_id")
    return {**result, "_is_direct_chat": True, "chat_id": opening.get("chat_id") if chat is None else chat,
            "origin_message_ref": result.get("origin_message_ref") or opening}


def interrupted_main_turn(root, task_id, result, when, binding, cause, room_rule=None):
    """The technical end (``cause``) of my human's own turn, never moved or bound to a project (``binding``): one
    the owner door admitted (``run_origin``'s ``owner_ingress`` from the turn's own source, at its top level or in its
    metadata, or its admitting row's ref ``_observed_turn`` reads: typed words, a late card answer or a card press
    alike; never an agent's note, nor work its metadata names another's) in Main's own chat, or elsewhere only when the
    row that opened it reads in Main by the room rule (``_opening_row``), as a Telegram bridge's owner rows and the host's
    copies of late answers and presses there do, unless the host gave that row's turn a Project. Beside its answer's
    delivery to that chat and its Continue offer, that row's exact reader and Main's onward one: a recorded end to
    read, never a retry, a start, a notice, a request or authority to resume; whether anything remains is the reader's
    judgment, even after a delivered final, whose recorded facts prove its send, never that the work was complete."""
    from ouroboros.consciousness_authority import WORK_KIND_OWNER, work_kind
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.project_dialogue import owner_message_ref_is_valid

    turn = _observed_turn(result)
    chat, meta = turn.get("chat_id"), _record(turn.get("metadata"))
    ref = turn.get("origin_message_ref") or meta.get("origin_message_ref")  # as Continue reads it
    ref = ref if owner_message_ref_is_valid(ref) and ref["chat_id"] == chat else None
    if (not turn.get("_is_direct_chat") or type(chat) is not int or chat < 1 or binding.get("project_id")
            or not run_origin(turn)["owner_ingress"] or (meta and work_kind(meta) != WORK_KIND_OWNER)
            or (chat != WEB_UI_CHAT_ID and ref is None)):
        return ""
    address, shown = _opening_row(root, ref, room_rule or RoomRuleRead(root)) if ref else (None, False)
    if chat != WEB_UI_CHAT_ID and not shown:
        return ""  # outside Main's own chat, a turn is Main's only as its opening row reads there
    if shown:
        opening = (f"my human's opening row {address}: memory_read(rows=true, room_id='1', from={address!r}, "
                   f"to={address!r}) reads that row; from={address!r} alone reads Main on from it, every turn's rows")
    else:
        opening = "opening row unavailable ({})".format("no complete Main identity recorded" if ref is None else
                                                        "no single stored row has its identity" if address is None
                                                        else "its row does not read in Main")
    title, continuing, authored = _turn_facts(result, task_id)
    return (f"- Interrupted Main turn {title} ({task_id}), {when}: {cause}, as recorded, neither a request nor "
            f"authority to resume; Main answer {_answer_delivery(root, result, chat)}; {continuing}; {authored}"
            f"{opening}; get_task_result(task_id={task_id!r})")


class _WakeRead:
    """One strict read a wake makes at its first row needing it, then shares with every other: never earlier, never
    kept past the wake. A failed read stays this wake's answer for every row needing it, each of whose transitions the
    next wake asks again."""

    def __init__(self, root):
        self.root, self._read = root, None

    def __call__(self):
        if self._read is None:
            try:
                self._read = self._load()
            except Exception as exc:
                self._read = exc
        if isinstance(self._read, Exception):
            raise self._read
        return self._read


class RoomRuleRead(_WakeRead):
    """Check every identity once against the wake's original document, never a display subset."""

    def __init__(self, root, projects=None):
        super().__init__(root)
        self.projects = projects

    def _load(self):
        from ouroboros.consciousness_standing import WakeProjects
        from ouroboros.room_membership import HistoryReservations

        rows = (self.projects or WakeProjects(self.root, set())).reservations()
        return HistoryReservations(rows)

    def for_row(self, row):
        from ouroboros.room_membership import reply_keys

        index = self()
        chats = index.by_chat.keys()
        rooms = _OpeningRooms.for_tasks(self.root, reply_keys(self.root, row), reserved=index.by_id, history_chats=chats)
        # Setting RoomResolver.index would also switch off the strict check of a binding's own task id.
        rooms.reservations = index
        return chats, rooms


class _OpeningRooms(RoomResolver):
    """Borrow both history indexes. Keep strict binding keys even for rooms whose launch route is broken."""

    def home_reservations(self, chat_id):
        home = self.reservations.room(chat_id)
        return [home] if home else []


class RegistryRead(_WakeRead):
    """The terminal delivery registry's document (``terminal_delivery.terminal_answer_receipts``), for the adopted
    answers whose own registry read failed (``_registered_end``): read only, no binding, send or search."""

    def _load(self):
        from supervisor.terminal_delivery import _read_registry

        return _read_registry(self.root)


def _opening_row(root, ref, room_rule):
    """``(address, shown)``: the content address of the stored row that opened my human's turn, found by the turn's
    recorded identity alone (``ref``) through the indexed owner-source reader
    (``project_dialogue.resolve_owner_message_source``), and whether the room rule Main's reader
    ``memory_read(rows=true, room_id='1')`` admits by (``room_membership.row_rooms``, under ``room_rule``) puts that one
    row in Main: the line names exactly the read it gives. A bundled bridge's Reply the host gave a Project
    (``telegram_room_chat_id``) reads in Main too, but opened that Project's turn (``server_owner_routing``): never
    Main's. ``(None, False)`` when no single stored inbound row has that identity. Raises ``TransitionUnreadable``
    while the history, still importing included, or the reservations and bindings deciding the row's rooms cannot be
    read (a registry lost beside its surviving evidence is one): unknown, never Main or absent."""
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.project_dialogue import resolve_owner_message_source
    from ouroboros.room_membership import OpeningUnavailable, row_rooms

    try:
        row = resolve_owner_message_source(root, ref)
        if row is None or row.get("direction") != "in":
            return None, False
        address, room = row_address(row), _record(row.get("reply_to")).get("telegram_room_chat_id")
        if type(room) is int and room > 0:
            return format_address(address), False
        projects, rooms = room_rule.for_row(row)
        shown = WEB_UI_CHAT_ID in row_rooms(address["chat_id"], row, projects, rooms)
        if not shown and WEB_UI_CHAT_ID in rooms.reply_gaps:
            raise OpeningUnavailable("Main membership depends on an unreadable Reply")
        return format_address(address), shown
    except Exception as exc:
        raise TransitionUnreadable("opening row", type(exc).__name__) from exc


def _answer_delivery(root, result, destination):
    """The final answer at its local destination, the project room a move bound or Main (``current_answer_delivery``).
    Stop/host notices and generic tool effects are not this answer; given-up automatic attempts prove no absence."""
    from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL
    from ouroboros.terminal_projection import current_answer_delivery

    # Recovery preserves the producer stamp. A host salvage can have a delivered `final:` receipt too,
    # but that is a System notice.
    words = result.get("result")
    if (type(destination) is not int or destination < 1 or result.get("wake_silent")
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
