"""Resolve owner chat/quiz/mailbox membership; action meaning belongs to Main.

No skill permissions or lifecycle grants are inferred here. Callers validate their
actual actor and selected target before interpreting this exact source.
"""
from __future__ import annotations

import json
import pathlib
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Optional


DELIVERED_KEYS = ("chat_id", "client_message_id", "row_sha256", "ts")
# Optional evidence beside the row, never its identity; the last two as a chat told them (``owner_held_state.place_clock``).
WORD_CLOCK_FIELDS = ("received", "delivered", "sent_at", "edited_at")
# My human's speech in a live call is a program's recognition of it, never words they wrote (their decision, 7 Nov 2026).
# Its stamp says so in the place where a typed message says ``owner`` (``owner_words.words_stamp``).
SPEECH = {"live_call": "owner's speech in a live call as a program recognized it, not verbatim",
          "call_transcript_revision": "a program's later recognition of the owner's speech, not a new message"}
# The same fact in a frame that quotes such a row byte for byte (``owner_relay.carried_quote_line``).
QUOTED_SPEECH = "as a program recognized their speech in a live call"


def recognized_speech(row: Any) -> str:
    """Which recognition of my human's speech in a live call a chat row holds, by its name in ``SPEECH``; ``""`` for any
    other row, a program's note and another fact of the host about a call among them. A later one is the host's row
    beside the first (``live_conversation.caption``): no owner row (``dialogue_provenance.non_owner_author``), yet it
    corrects one."""
    if (not isinstance(row, Mapping) or row.get("direction") != "in" or row.get("source") != "live_call"
            or row.get("declared_author") or row.get("system_type")):
        return ""
    if not (fact := row.get("host_fact")):
        return "live_call"
    return "call_transcript_revision" if isinstance(fact, Mapping) and fact.get("kind") == "call_transcript_revision" else ""


def speech_label(row: Any) -> str:
    """The author's label of a call utterance for a reader of single rows; ``""`` for any other row."""
    phrase = SPEECH.get(recognized_speech(row), "")
    return phrase[:1].upper() + phrase[1:]


def verified_delivery(row: Any) -> dict[str, str]:
    """The chat row an already-delivered copy verified for a listed owner row (``delivered``: its room, client id, digest and
    accept time), as it may be shown beside that row: only a record naming its room, time and digest, for a row that names
    no physical row of its own and no other room or client id. Absence or a conflict fills nothing, and what it names
    never replaces the row's own identity (``msg_id``, ids) or its receipt (``ts``, ``received``)."""
    if not isinstance(row, dict) or row.get("row_sha256") or not isinstance(raw := row.get("delivered"), dict):
        return {}
    fact = {key: str(raw[key]) for key in DELIVERED_KEYS if raw.get(key)}
    if not (fact.get("chat_id") and fact.get("ts") and fact.get("row_sha256")) or any(
            str(row.get(key) or "") not in ("", fact.get(key, "")) for key in ("chat_id", "client_message_id")):
        return {}
    return fact


def word_clock_facts(item: Mapping[str, Any], *, corpus: bool = False) -> dict[str, Any]:
    """The receipt, when a chat's message was written and edited, and the source clock a verified delivery supplied,
    without that delivery's identity."""
    from ouroboros.deadline_utils import parse_deadline_ts

    delivered = item.get("delivered")
    if not isinstance(delivered, Mapping):
        delivered = {}
    elif corpus:
        delivered = verified_delivery(item)
    facts = {key: item[key] for key in ("received", "sent_at", "edited_at")
             if isinstance(item.get(key), str) and parse_deadline_ts(item[key])}
    room, when = delivered.get("chat_id"), delivered.get("ts")
    if (not item.get("row_sha256") and isinstance(room, str) and room
            and isinstance(when, str) and parse_deadline_ts(when)):
        facts["delivered"] = {"chat_id": room, "ts": when}
    return facts


def answer_submission_key(card_id: str, request_id: str) -> str:
    """Identity of a living submission; the digest alone does not prove the store accepted it."""
    return sha256(json.dumps([card_id, request_id]).encode()).hexdigest()


def same_answer_submission(left, right, *, bound=False):
    """A store-defined submission, or the same full physical row. Never equate delivery aliases or form values."""
    from ouroboros.answer_facts import ANSWER_SUBMISSION
    from ouroboros.chat_chain import _FULL_DIGEST

    def decision(row):
        fact = row.get("answer_input") if isinstance(row.get("answer_input"), Mapping) else row
        if row.get(ANSWER_SUBMISSION):
            return (ANSWER_SUBMISSION, row[ANSWER_SUBMISSION])
        if fact.get("quiz_id") and fact.get("source_task_id"):
            return ("quiz", fact["source_task_id"], fact["quiz_id"])
        return ()

    before, after = decision(left), decision(right)
    if before and after:
        return before == after
    cards = [next((view["card_id"] for view in (row, row.get("reply_to"), row.get("answer_input"))
                   if isinstance(view, Mapping) and view.get("card_id")), None) for row in (left, right)]
    if all(cards) and cards[0] != cards[1]:
        return False
    digest = left.get("row_sha256")
    return bound or isinstance(digest, str) and digest == right.get("row_sha256") and bool(_FULL_DIGEST.fullmatch(digest))


def _corpus_keys(row: Mapping[str, Any]) -> set:
    """One carried row's identities: client ids are scoped by chat when a carrier names one."""
    keys = set()
    if msg_id := str(row.get("msg_id") or "").strip():
        keys.add(("msg_id", msg_id))
    if client_id := str(row.get("client_message_id") or "").strip():
        keys.add(("client_message_id", client_id, str(row.get("chat_id") or "").strip()))
    return keys or {("words", str(row.get("source") or ""), str(row.get("content") or ""))}


def same_corpus_source(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Prefer the complete row identity. Older carriers may name only their delivery or scoped client id."""
    if left.get("row_sha256") or right.get("row_sha256"):
        return left.get("row_sha256") == right.get("row_sha256")
    if left.get("ts") and right.get("ts") and left["ts"] != right["ts"]:
        return False
    left_id, right_id = str(left.get("client_message_id") or "").strip(), str(right.get("client_message_id") or "").strip()
    if left_id and left_id == right_id:
        left_chat, right_chat = str(left.get("chat_id") or "").strip(), str(right.get("chat_id") or "").strip()
        return not left_chat or not right_chat or left_chat == right_chat
    return bool(_corpus_keys(left) & _corpus_keys(right))


def same_opening(row, ref, address, original, words, index, *, typed=False):
    """Join an ordinary Continue reading to its opening; legacy aliases do not prove an exact selected quiz."""
    if row.get("row_sha256") and ref.get("row_sha256"):
        return row["row_sha256"] == ref["row_sha256"]
    msg_id = row.get("msg_id") or ""
    if not msg_id.startswith("row:") and row.get("client_message_id"):
        if typed and not ref.get("row_sha256"):
            return (row["client_message_id"] == ref.get("client_message_id")
                    and str(row.get("chat_id")) == str(ref.get("chat_id")))
        return _same_opening_client(row, ref, original, words)
    if msg_id:
        return msg_id == address
    # The start writer put its anonymous original first; a card never takes an anonymous identity.
    return not typed and not (row.get("carried") or index or row.get("source") != "origin_message")


def _same_opening_client(row, ref, original, words):
    """A client-only carrier needs a matching room, time and payload to stand for an exact opening."""
    if row["client_message_id"] != str(ref.get("client_message_id") or ""):
        return False
    room, stamp = row.get("chat_id"), row.get("ts")
    if ref.get("row_sha256"):
        return (room is not None and str(room) == str(ref.get("chat_id")) and bool(stamp) and stamp == ref.get("ts")
                and words == original.get("content")
                and ("attachments" not in row or row["attachments"] == (original.get("attachments") or [])))
    return (room is None or ref.get("chat_id") is None or str(room) == str(ref["chat_id"])) and stamp in (None, ref.get("ts"))


def _living_card_facts(row: Mapping[str, Any]) -> tuple:
    fields = row.get("reply_to") or row.get("answer_input")
    fields = fields if isinstance(fields, Mapping) else {}
    return (fields.get("card_id"), fields.get("address") or fields.get("reply_address"),
            row.get("source_task_id") or fields.get("source_task_id"),
            fields.get("pressed_label"), fields.get("form"), str(row["chat_id"]) if row.get("chat_id") not in (None, "") else "",
            *(json.dumps(value, sort_keys=True) if (value := fields.get(key)) is not None else None
              for key in ("submitted_values", "entered_fields")))


def original_owner_ts(row: Mapping[str, Any]) -> str:
    """Only a known original timestamp, not a displayed mailbox receipt."""
    ts = str(row.get("ts") or "")
    return "" if row.get("carrier") == "mailbox" or ts.startswith("received ") else ts


def legacy_form_variant(row: Mapping[str, Any], *, named: bool) -> tuple | None:
    """Compare retained sightings of an old form without turning their data or delivery alias into an identity.

    A named sighting's known original time can distinguish it from another under the same weak alias. At the
    same time and alias the caller still checks for contradictory data. An anonymous sighting can repeat a
    copy of the same evidence, not another form with the same host-rendered notice. Neither key is stored.
    """
    from ouroboros.answer_facts import (
        ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, OWNER_CARD_INPUT, OWNER_PRESS, has_living_card, unrecorded_form_key,
    )
    from ouroboros.deadline_utils import parse_deadline_ts

    if (row.get("source") not in (OWNER_CARD_INPUT, OWNER_PRESS, "owner_mailbox")
            or any(row.get(key) for key in ("row_sha256", "quiz_id", ANSWER_SUBMISSION, ANSWER_ACCEPTED_AT))
            or str(row.get("msg_id") or "").startswith("row:") or not has_living_card(row) or unrecorded_form_key(row) is None):
        return None
    ts = original_owner_ts(row)
    if ts == row.get("received") or parse_deadline_ts(ts) is None:
        ts = ""  # Continue's older mailbox projection copied the receipt into both fields.
    if named:
        return ("legacy_form_time", ts) if ts else None
    return ("legacy_form_data", ts, json.dumps((*_living_card_facts(row), row.get("attachments") or []), sort_keys=True))


def conflicting_living_card_alias(left: Mapping[str, Any], right: Mapping[str, Any], *, enrich=False) -> bool:
    """Rule out a weak alias; compare typed data as well before lending a stronger identity."""
    a, b = _living_card_facts(left), _living_card_facts(right)
    if not (a[0] or b[0]):
        return False
    if (x := original_owner_ts(left)) and (y := original_owner_ts(right)) and x != y:
        return True
    if enrich:
        from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION

        if any(left.get(k) and right.get(k) and left[k] != right[k] for k in (ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION)):
            return True
    return any(x not in (None, "") and y not in (None, "") and (type(x) is not type(y) or x != y)
               for x, y in zip(a if enrich else a[:-2], b))


def _forwarded_form_receipt(mail, reading):
    """Pair an exact forward's structural address with facts this or an earlier Continue already read."""
    from ouroboros.answer_facts import ANSWER_SUBMISSION, living_card_input
    from ouroboros.card_store import late_press_ref

    chained = mail is None
    if chained:
        try:
            mail = json.loads(reading["exact_row"])
        except (TypeError, ValueError):
            return None
    if (not isinstance(mail, dict) or mail.get("kind") != "owner_text"
            or not isinstance(alias := mail.get("msg_id"), str) or not alias
            or (chained and alias != reading.get("msg_id"))):
        return None
    if not (press := late_press_ref(mail.get("card_press"))):
        return None
    card, request, asker = press["card_id"], press["request_id"], press["task_id"]
    client = f"card_input:{card}:{request}"
    if mail.get("client_message_id") != client:
        return None
    token = answer_submission_key(card, request)
    if chained:
        snapshot, reply = press.get("submission"), reading.get("reply_to")
        # Older Continue retained the exact mail alongside an already-read form, sometimes before submission stamps.
        # An old snapshot's empty values also describe buttons; only the retained form reading proves its kind.
        if (isinstance(reply, Mapping) and reply.get("form") is True
                and isinstance(values := reply.get("submitted_values"), dict)
                and reading.get("source_task_id") == asker and reply.get("card_id") == card
                and reply.get("address") == f"card {card} of task {asker}"
                and reading.get("client_message_id") in (None, "", client)
                and reading.get(ANSWER_SUBMISSION, token) == token
                and (snapshot is None or "form" not in snapshot and
                     json.dumps([snapshot["label"], snapshot["values"], snapshot.get("entered")], sort_keys=True) ==
                     json.dumps([reply.get("pressed_label"), values, reply.get("entered_fields")], sort_keys=True))):
            return (alias, client), {"reply_to": reply, "source_task_id": asker}
        if snapshot is not None:
            reading = living_card_input(mail, embedded_only=True)
    reply = reading.get("reply_to")
    if (reading.get(ANSWER_SUBMISSION) != token
            or reading.get("source_task_id") != asker or not isinstance(reply, Mapping) or reply.get("card_id") != card):
        return None
    # The displayed timestamp on retained mail belongs to delivery, not the form's original occurrence.
    return (alias, client), {"reply_to": reply, "source_task_id": asker}


def legacy_form_receipt_check(gaps: list[str]):
    """Compare exact forwards against each dated legacy reading before either is reduced to a listing.

    A later copy can supply the matching client id even if it never changes the displayed row. The delivery
    alias alone proves neither the link nor a clock. The index is local to this check and alters no source.
    """
    readings, receipts = {}, {}

    def record(own, other, key, facts):
        if any(conflicting_living_card_alias(facts, prior, enrich=True) for prior in other.get(key, ())):
            gaps.append("owner_message_identity_conflict")
        own.setdefault(key, []).append(facts)

    def observe(identity, row, mail, *, chained):
        # Only the exact mailbox pass and a prior Continue's retained rows own this evidence.
        if (mail is not None or (chained and row.get("exact_row"))) and (receipt := _forwarded_form_receipt(mail, row)):
            record(receipts, readings, *receipt)
        if (mail is None and isinstance(identity, tuple) and identity[0]
                and (alias := row.get("msg_id")) and (client := row.get("client_message_id"))):
            record(readings, receipts, (alias, client), row)

    return observe


def held_card_facts(row: Mapping[str, Any]) -> dict:
    """Submission facts carried on a held row, without consulting its card store."""
    from ouroboros.answer_facts import carried_form_reading, living_card_input
    from ouroboros.chat_chain import _row_chat_id

    return {**(living_card_input(row, embedded_only=True) or carried_form_reading(row)),
            "chat_id": _row_chat_id(row), "ts": row.get("ts")}


def held_twin(item: Mapping[str, Any], held: Mapping[str, Any], *, root=None, opening="", by_digest=None) -> Mapping[str, Any]:
    """One held chat source matching every fact of a retained reading. Where physical digests are known,
    a caller can share a lazy index within its pass rather than hash the whole inbox per answer. Legacy
    readings can still name their source by client or card. No unique match: ``{}``."""
    quiz, asker = str(item.get("quiz_id") or ""), str(item.get("source_task_id") or "")
    from ouroboros.answer_facts import answered_card_source, recorded_reading
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.owner_relay import origin_files, owner_row_address, owner_row_identity, owner_text, source_words
    matches = {}
    address = str(item.get("msg_id") or "")
    client = str(item.get("client_message_id") or (address if item.get("source") == "direct_incoming" and not address.startswith("row:") else ""))
    candidates = held.values()
    if by_digest is not None and (identity := item.get("row_sha256")):
        if not by_digest:
            for candidate in candidates:
                if isinstance(candidate, Mapping):
                    by_digest.setdefault(owner_row_identity(candidate)["row_sha256"], []).append(candidate)
        candidates = by_digest.get(identity, ())
    for row in candidates:
        if not isinstance(row, Mapping):
            continue
        if item.get("chat_id") not in (None, "") and str(item["chat_id"]) != str(_row_chat_id(row)):
            continue
        if ((when := original_owner_ts(item)) and when != row.get("ts")) or (
                address.startswith("row:") and address != owner_row_address(row)):
            continue
        digest = owner_row_identity(row)["row_sha256"]
        if (item.get("row_sha256") and item["row_sha256"] != digest
                or client and client != str(row.get("client_message_id") or "")):
            continue
        if quiz:
            block, task = answered_card_source(row, row.get("_owner_source_root") or root)
            if (quiz, asker) != (str((block.get("quiz_id") if isinstance(block, Mapping) else "") or ""), str(task or "")):
                continue
        if item.get("row_sha256") or address.startswith("row:") or client or quiz and asker:
            matches[digest] = row
    if len(matches) != 1:
        return {}
    digest, twin = next(iter(matches.items()))
    # A partial old note can describe its own held message, but a client id alone cannot make it the opening.
    if digest == opening and not (item.get("row_sha256") or address.startswith("row:") or quiz and asker
                                  or original_owner_ts(item) and item.get("chat_id") not in (None, "")):
        return {}
    # Content can contradict an identity, never choose between candidates; an older reader's text of its card agrees.
    if conflicting_living_card_alias(item, held_card_facts(twin), enrich=True):
        return {}
    if item.get("words", item.get("content")) not in (owner_text(twin), source_words(twin)) and not recorded_reading(twin, item, twin.get("_owner_source_root") or root):
        return {}
    if "attachments" in item and item["attachments"] not in (twin.get("attachments") or [], origin_files(twin, root)):
        return {}
    return twin


def read_held_answer(item, twin, root):
    """Only the same held answer may supply its card, including the earlier exact signature of a program's question."""
    from ouroboros.answer_facts import accepted_answer_stamp, retained_card_input

    reading = retained_card_input(twin, twin.get("_owner_source_root") or root)
    prior, current = item.get("reply_to"), reading.get("reply_to")
    same_reply = not prior or same_answered_card_reply(prior, current, reading.get("source_task_id"))
    if item.get("quiz_id") and item.get("row_sha256") and (not same_reply or any(
            reading.get(k) != item.get(k) for k in ("source", "content"))):
        return item
    if conflicting_living_card_alias(item, reading, enrich=True):
        return None
    if same_answer_submission(
            item, reading, bound=str(item.get("msg_id") or "").startswith("row:") or bool(original_owner_ts(item) and item.get("chat_id"))):
        if same_reply:
            item = {**item, "reply_to": current}
        return {**item, **accepted_answer_stamp(reading, retained=True)}
    return item


def safety_reading_id(row: Mapping[str, Any]) -> str:
    """Fallback for comparison with prior readings only; neither an address nor an accepted decision."""
    from ouroboros.project_dialogue import _text_sha256

    key = f"words {_text_sha256(row.get('content'))} {row.get('ts') or ''}"
    facts = _living_card_facts(row)
    return f"{key} {sha256(json.dumps(facts).encode()).hexdigest()}" if facts[0] else key


def safety_addressed_reading(row: Mapping[str, Any], candidates: Mapping[str, Any]) -> Mapping[str, Any]:
    """A canonical address can lend its digest only when the retained facts agree."""
    if len(candidates) != 1:
        return row
    digest, sources = next(iter(candidates.items()))
    readings = [held_card_facts(source) if held else source for source, held in sources]
    if (any(conflicting_living_card_alias(row, known, enrich=True) for known in readings)
            or _living_card_facts(row)[0] and not any(_living_card_facts(known)[0] for known in readings)):
        return row
    return {**row, "row_sha256": digest}


def same_corpus_answer(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Choose one corpus projection without minting an identity or a clock for a legacy delivery."""
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, OWNER_CARD_INPUT, OWNER_PRESS, unrecorded_form_key

    if same_answer_submission(left, right):
        return True
    # A legacy data-only form or explicit button can share a display row; a stamped answer needs the proof above.
    source = left.get("source")
    identity_fields = ("row_sha256", ANSWER_SUBMISSION, ANSWER_ACCEPTED_AT, "quiz_id")
    if (source not in (OWNER_CARD_INPUT, OWNER_PRESS) or right.get("source") != source
            or any(key in row for row in (left, right) for key in identity_fields)):
        return False
    a, b = left.get("reply_to"), right.get("reply_to")
    if not (isinstance(a, Mapping) and isinstance(b, Mapping) and left.get("source_task_id")
            and left["source_task_id"] == right.get("source_task_id") and a.get("card_id")
            and a["card_id"] == b.get("card_id") and a.get("address") == b.get("address")):
        return False
    if conflicting_living_card_alias(left, right):
        return False
    named = any(str(left.get(key) or "").strip() for key in ("msg_id", "client_message_id"))
    if source == OWNER_PRESS:
        label = a.get("pressed_label")
        return bool(named and a.get("form") is False and b.get("form") is False and a.get("address")
                    and isinstance(label, str) and label and label == b.get("pressed_label")
                    and same_corpus_source(left, right))
    # Python container equality doesn't distinguish JSON true from 1 in a form's submitted data.
    return same_corpus_source(left, right) if named else left == right and unrecorded_form_key(left) == unrecorded_form_key(right)


def _safety_submission_key(row, field_answer):
    """Internal lookup only: the old mailbox writer carried a typed living-card Reply and the full delivery id.

    A legacy key can join only an already-stamped submission for that card, never another legacy key.
    The lookup key itself never becomes a Safety identity, clock or approval.
    """
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, OWNER_CARD_INPUT, OWNER_PRESS, accepted_answer_stamp
    from ouroboros.card_store import valid_card_id
    from ouroboros.owner_mailbox import KIND_CARD_INPUT

    reply = row.get("reply_to")
    source = row.get("source")
    if (not isinstance(reply, Mapping) or type(form := reply.get("form")) is not bool or row.get("quiz_id") or
            not valid_card_id(card_id := reply.get("card_id")) or
            source not in ("owner_mailbox", OWNER_CARD_INPUT, OWNER_PRESS) or not form and source != OWNER_PRESS):
        return None
    # _words_rows puts the author in answer_input and the mailbox id behind row_ref's 'msg ' prefix.
    # Undo that naming only for this comparison, not on the reader's address or on a raw mailbox id.
    address, asker = reply.get("address"), (field_answer if field_answer is not None else row).get("source_task_id")
    stem = f"card {card_id} of task "
    if (not isinstance(address, str) or not address.startswith(stem) or address == stem or
            asker is not None and (not isinstance(asker, str) or address != stem + asker)):
        return None
    shape = (address, source, form)
    if token := accepted_answer_stamp(row, retained=True).get(ANSWER_SUBMISSION):
        return (True, *shape, token)
    # mailbox_mail_kind marks the form's words, never a wordless action or unknown wording.
    if (ANSWER_SUBMISSION in row or ANSWER_ACCEPTED_AT in row or row.get("row_sha256") or
            row.get("mail_kind") != (KIND_CARD_INPUT if source == "owner_mailbox" else None) or not asker):
        return None
    msg_id, stem = row.get("msg_id"), f"card_input:{card_id}:"
    if field_answer is not None:
        if field_answer.get("card_id") != card_id or not isinstance(msg_id, str) or not msg_id.startswith("msg "):
            return None
        msg_id = msg_id.removeprefix("msg ")
    request = msg_id.removeprefix(stem) if isinstance(msg_id, str) and msg_id.startswith(stem) else ""
    return (False, *shape, answer_submission_key(card_id, request)) if request and request == request.strip() else None


def list_safety_reading(row, target, refs, rows, kept, *, field_answer=None):
    """Join proven deliveries without reassigning their addresses or allowing a hint to become an alias."""
    from ouroboros.answer_facts import ANSWER_SUBMISSION, accepted_answer_stamp

    # A helper's legacy field separates the as-asked card from the delivery, but still names the asking task.
    if field_answer and field_answer.get("card_id") and field_answer.get("source_task_id") and not row.get("row_sha256"):
        row = {**row, "source_task_id": field_answer["source_task_id"]}
    key = _safety_submission_key(row, field_answer)
    legacy_match = kept.get((not key[0], *key[1:])) if key else None
    if legacy_match:
        before, after = legacy_match["reply_to"], row["reply_to"]
        if any(json.dumps(before[field], sort_keys=True) != json.dumps(after[field], sort_keys=True)
               for field in ("pressed_label", "submitted_values", "entered_fields") if field in before and field in after):
            legacy_match = None  # conflicting submission facts do not share the accepted clock
    prior = legacy_match or next((item for ref in refs if (item := kept.get(ref)) is not None and (
        not (row.get(ANSWER_SUBMISSION) or item.get(ANSWER_SUBMISSION) or conflicting_living_card_alias(item, row))
        or same_answer_submission(item, row))), None)
    if prior is None:
        rows.append(prior := dict(row))
    elif legacy_match:
        for name, value in accepted_answer_stamp(row, retained=True).items():
            prior.setdefault(name, value)  # copy only the existing stamp; the first delivery keeps its own provenance
    else:
        merge_safety_reading(prior, row, target)
        refs = refs if row.get(ANSWER_SUBMISSION) else ()
    for ref in (*refs, key) if key else refs:
        if kept.setdefault(ref, prior) is not prior:
            kept[ref] = None
    return prior


def merge_safety_reading(listed, row, target):
    """Enrich an already matched listing, without transferring a physical row's provenance to another delivery."""
    from ouroboros.answer_facts import accepted_answer_stamp, merged_card_reply, preferred_form_reading

    if row.get("row_sha256") and row["row_sha256"] == listed.get("row_sha256"):
        reading = preferred_form_reading(listed, row)
        listed.update({key: reading[key] for key in ("source", "content", "reply_to") if key in reading})
        # A pre-update projection of this exact card could name its publisher instead of the program.
        reply = row.get("reply_to")
        if reply and same_answered_card_reply(listed.get("reply_to"), reply, listed.get("source_task_id")):
            listed["reply_to"] = reply
    clock = accepted_answer_stamp(row, retained=True) if same_answer_submission(listed, row) else {}
    listed.update({key: row[key] for key in ("reply_to", "ts", *clock) if row.get(key) and not listed.get(key)})
    if kind := exact_twin_mail_kind(listed, row):
        listed["mail_kind"] = kind
    if merged := merged_card_reply(listed.get("reply_to"), row.get("reply_to")):
        listed["reply_to"] = merged
    reply = listed.get("reply_to")
    if (row.get("reply_citation") and not listed.get("reply_citation") and target.get("address")
            and isinstance(reply, Mapping) and reply.get("address") == target["address"]):
        listed.update(reply_citation=row["reply_citation"], reply_to=row["reply_to"])


def exact_twin_mail_kind(kept: Mapping, twin: Mapping, *, body="content") -> str:
    """Copy a missing kind only between identical readings of a physical row. Callers supply typed rows or
    validate the result when reading raw records (Continue); this comparison doesn't certify the kind."""
    from ouroboros.chat_chain import _FULL_DIGEST

    digest = kept.get("row_sha256")
    if (not kept.get("mail_kind") and isinstance(kind := twin.get("mail_kind"), str)
            and isinstance(digest, str) and digest == twin.get("row_sha256")
            and _FULL_DIGEST.fullmatch(digest) and body in kept and body in twin
            and kept[body] == twin[body] and kept.get("source") == twin.get("source") == "owner_mailbox"):
        return kind
    return ""


def same_answered_card_reply(recorded, current, asker):
    """Exact current or legacy frame of a proved Reply; use after binding the answer to its source."""
    from ouroboros.answer_facts import PROGRAM_CARD_AUTHOR, is_answered_card

    return recorded == current or (is_answered_card(current) and current.get("author") == PROGRAM_CARD_AUTHOR
                                   and recorded == {**current, "author": f"Ouroboros, task {asker}"})


def continued_card_reply(row):
    """A compact card names its publisher; only an otherwise exact retained Reply names its author."""
    from ouroboros.answer_facts import answered_card_reply, is_answered_card

    asker, retained = row.get("source_task_id"), row.get("reply_to")
    compact = answered_card_reply(row.get("card"), asker)
    if is_answered_card(retained) and same_answered_card_reply(compact, retained, asker):
        return dict(retained)
    return {**compact, "author": "an unrecorded author"} if compact else {}


def carded(row: dict[str, Any], source: Any, root: Any = None) -> dict[str, Any]:
    """An exact card's identity, acceptance clock and files beside the words it records."""
    from ouroboros.answer_facts import accepted_answer_stamp, answered_card, answered_card_reply, answered_card_source
    from ouroboros.chat_uploads import stored_refs

    block, asker = answered_card_source(source, root)
    card = answered_card(block, row["content"])
    if card and all(isinstance(value, str) and value for value in (asker, card.get("quiz_id"))):
        row.update(source_task_id=asker, quiz_id=card["quiz_id"], card=card, **accepted_answer_stamp(card))
        if (reply := answered_card_reply(block, asker)) and (
                not (prior := row.get("reply_to")) or same_answered_card_reply(prior, reply, asker)):
            row["reply_to"] = reply
        if files := stored_refs(block.get("attachments")):
            row.setdefault("attachments", files)
    return row


def selected_quiz_opening(original, physical, actual, saved, selected, *, physical_kind=""):
    """Rejoin the start or Continue writer's first corpus row to its exact quiz opening.

    The caller already validated the origin and identified the physical row, if any. This is a
    comparison of retained readings; it reads no history. The bound input proves the answer's facts;
    its matching corpus copy keeps the question and option details. An ordinary turn kept a late comment
    as ``initial_user``; only its exact inbound row can supply the kind missing from that reading.
    """
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, OWNER_PRESS, accepted_answer_stamp
    from ouroboros.owner_mailbox import KIND_OWNER_TEXT
    from ouroboros.owner_quiz import late_answer_ref
    from ouroboros.project_dialogue import _text_sha256, opening_words

    source = selected.get("source") if isinstance(selected, dict) else None
    ordinary_comment = source == "initial_user"
    ref, words = original["origin_message_ref"], original.get("content")
    if not (source in ("initial_user", "owner_mailbox", "owner_quiz_answer", OWNER_PRESS)
            and ref.get("row_sha256") and selected.get("row_sha256") == ref["row_sha256"]
            and str(selected.get("chat_id")) == str(ref["chat_id"]) and selected.get("ts") == ref["ts"]
            and selected.get("client_message_id", "") == ref["client_message_id"]
            and isinstance(words, str) and words.strip() and selected.get("content") == selected.get("words", words) == words
            and _text_sha256(words) == ref["text_sha256"]):
        return {}
    asker, quiz, target = (selected.get(key) for key in ("source_task_id", "quiz_id", "reply_to"))
    if not (isinstance(asker, str) and asker and isinstance(quiz, str) and quiz and isinstance(target, dict)
            and target.get("address") == f"quiz {quiz} of task {asker}" and not target.get("card_id")
            and isinstance(target.get("text"), str) and target["text"]):
        return {}
    if ordinary_comment:
        # The snapshot was bound by ingress, independently of the routed corpus. A generic initial_user
        # row or a different reading of this same address cannot supply an answered card.
        if (saved.get("source") != "owner_mailbox" or selected.get("mail_kind") or any(
                saved.get(key) != selected.get(key) for key in
                ("content", "source_task_id", "quiz_id", "pressed", ANSWER_ACCEPTED_AT))):
            return {}
        source = saved["source"]
    late = late_answer_ref(physical.get("late_answer")) if physical else None
    if physical and (physical.get("_owner_corpus_rebuilt") or "corpus_answer" in physical
                     or not actual.get("quiz_id") and (not late or (late["task_id"], late["quiz_id"]) != (asker, quiz))):
        return {}
    if actual.get("quiz_id"):
        # Where the physical source gives the body, require the entire card, not just the decision's address.
        if not same_answered_card_reply(target, actual.get("reply_to"), asker):
            return {}
        proved, target = actual, actual["reply_to"]
    else:
        proved = saved
        prior = original.get("reply_to")
        earlier = (original.get("input_source"), original.get("words"), original.get("source_task_id"),
                   original.get("quiz_id")) == (source, words, asker, quiz)
        if earlier and prior and prior != target and all(
                prior != opening_words({"source_input": saved}, legacy_quiz_reply=legacy).get("reply_to")
                for legacy in (False, True)):
            return {}  # do not replace a whole retained Reply with a stale or conflicting projection
        if saved.get("quiz_id") and saved.get("pressed") != selected.get("pressed"):
            return {}
        # A legacy late-answer reference alone proves only the existing mailbox reading, not a new source type.
        if not (saved.get("quiz_id") or source == "owner_mailbox" and late or earlier and prior == target):
            return {}
    bound = bool(proved.get("quiz_id"))
    stamp = accepted_answer_stamp(proved, retained=True) if bound else {}
    if bound and (proved.get("source") != source
                  or any(proved.get(key) != selected.get(key) for key in ("content", "source_task_id", "quiz_id"))
                  or selected.get(ANSWER_ACCEPTED_AT) not in (None, "", stamp.get(ANSWER_ACCEPTED_AT))
                  or ordinary_comment and proved.get("pressed") != selected.get("pressed")
                  or source == OWNER_PRESS and proved.get("pressed") != words):
        return {}
    kind = physical_kind if ordinary_comment and late else selected.get("mail_kind")
    return {"source": source, "content": words, "reply_to": target, "source_task_id": asker, "quiz_id": quiz, **stamp,
            **({"pressed": proved["pressed"]} if proved.get("pressed") else {}),
            **({"mail_kind": KIND_OWNER_TEXT} if bound and source == "owner_mailbox" and kind == KIND_OWNER_TEXT else {})}


def _valid_answered_quiz_block(row: Any) -> dict[str, Any]:
    """One answered card record if it carries an accepted answer and its asking request id, else ``{}``."""
    from ouroboros.chat_uploads import answer_evidence
    from ouroboros.owner_quiz import STATE_ANSWERED

    if not isinstance(row, dict) or row.get("state") != STATE_ANSWERED or not row.get("request_id"):
        return {}
    index = row.get("answered_index")
    options = row.get("options") or []
    label = options[index] if type(index) is int and 0 <= index < len(options) else ""
    # A Reply's file alone answers too (its stored upload or why none arrived); an empty entry does not.
    return row if label or str(row.get("comment") or "").strip() or answer_evidence(row.get("attachments")) else {}


def answered_quiz_block(drive_root: Any, task_id: str, quiz_id: Any) -> dict[str, Any]:
    """The answered card ``quiz_id`` of ``task_id`` exactly as its projection recorded it, else ``{}``.

    Scope is the caller's: ``resolve_owner_source`` admits only the calling task's own
    card; Continue reads only the card identity the producer carried into a start.
    """
    from ouroboros.owner_quiz import quiz_states

    return _valid_answered_quiz_block(quiz_states(drive_root, task_id).get(str(quiz_id or ""), {}))


def _recorded_answered_quiz(drive_root: pathlib.Path, task_id: str, quiz_id: str) -> tuple[dict[str, Any], Optional[dict]]:
    """The canonical ``quiz_answer`` history row of an evicted ordinary card, without borrowing ``delivery``."""
    from ouroboros import dialogue_store as ds
    from ouroboros.owner_quiz import STATE_ANSWERED
    from ouroboros.question_answers import answer_message_id

    source_id = answer_message_id(task_id, quiz_id)
    candidates = [
        entry.row for entry in ds.probe_rows(drive_root, "chat", [("client_message_id", source_id)], limit=8)
        if isinstance(entry.row, dict) and entry.row.get("client_message_id") == source_id
    ]
    if len(candidates) != 1:
        return {}, None
    row = candidates[0]
    kept = row.get("quiz")
    if (row.get("type") == "quiz_answer" and row.get("source") == "owner_quiz_answer"
            and row.get("direction") == "system" and row.get("task_id") == task_id
            and isinstance(kept, dict) and kept.get("quiz_id") == quiz_id
            and kept.get("state") == STATE_ANSWERED
            and not (kept.get("secret_request") or kept.get("secret_outcome"))):
        cleaned = _valid_answered_quiz_block({key: value for key, value in kept.items() if key != "delivery"})
        if cleaned:
            return cleaned, row
    return {}, None


def quotable_opening(ctx, root, ref):
    """An opening read for quotation may still inform attribution when its place no longer confirms the writer."""
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.owner_held_state import held_copy
    from ouroboros.owner_relay import quotable_owner_row
    from ouroboros.project_dialogue import resolve_owner_message_source
    from ouroboros.store import StoreError

    try:
        row = resolve_owner_message_source(root, ref)
    except StoreError:  # the archive is still importing; nothing to hold
        return None
    if quotable_owner_row(row, root):
        return row
    if row and ref.get("row_sha256") and row_provenance(row) == "place":
        ctx._unheld_place_opening = held_copy(row, root)
    return None


def place_source_rows(evidence: Mapping, metadata: Any = None, origin: Any = None):
    """Physical Place events available for attribution, and (digest, None) for a known but unreadable Place opening.
    A missing row can only withhold attribution. Legacy snapshots may name the channel alongside files; visibility
    alone says nothing about the channel. No store reads and no new quote handles."""
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.owner_held_state import owner_row_identity

    metadata = metadata if isinstance(metadata, Mapping) else {}
    origin = metadata.get("origin_message_ref") if origin is None else origin
    missing = origin.get("row_sha256") if isinstance(origin, Mapping) else None
    snapshot = metadata.get("origin_message_snapshot")
    for row in evidence.values():
        if isinstance(row, Mapping) and row_provenance(row) == "place":
            digest = owner_row_identity(row)["row_sha256"]
            if digest == missing:
                missing = None
            yield digest, row
    if (missing and isinstance(snapshot, Mapping)
            and (snapshot.get("from_place") is True or row_provenance(snapshot) == "place")):
        yield missing, None


def _recorded_row(drive: Any, row: Any, recorded: dict[str, Any]) -> bool:
    """Whether ``row`` is physically the origin a task's start recorded: by its digest, or, for an origin recorded
    before digests, by the one readable original that older reference resolves to (an ambiguous one names none)."""
    from ouroboros.chat_chain import source_row_id
    from ouroboros.project_dialogue import resolve_owner_message_source

    if not row:
        return False
    digest = recorded.get("row_sha256")
    if digest is None:
        original = resolve_owner_message_source(drive, recorded)
        digest = source_row_id(original) if original else None
    return digest is not None and digest == source_row_id(row)


def resolve_owner_source(ctx: Any, source: Any) -> dict[str, Any]:
    """Resolve an actual owner source belonging to this task's conversation: words of theirs, never a forward's."""
    from ouroboros.places import forwarded_row
    from ouroboros.tool_access import canonical_data_root

    if not isinstance(source, dict):
        return {}
    drive = canonical_data_root(ctx)
    task_id = str(getattr(ctx, "task_id", "") or "")
    kind = source.get("kind")
    if kind == "chat":
        from ouroboros.chat_chain import _row_chat_id
        from ouroboros.project_dialogue import build_owner_message_ref, owner_message_ref_is_valid, resolve_owner_message_source
        from ouroboros.task_status import load_effective_task_result

        ref = source.get("ref")
        if not owner_message_ref_is_valid(ref):
            return {}
        task = load_effective_task_result(drive, task_id, materialize_artifacts=False) if task_id else {}
        chat_id = getattr(ctx, "current_chat_id", None)
        recorded = (task or {}).get("origin_message_ref")
        if ref.get("chat_id") != chat_id and not owner_message_ref_is_valid(recorded):
            return {}
        row = resolve_owner_message_source(drive, ref)
        # Another room's message is this task's own only as the physical row its start recorded, however many of
        # its fields the selector names: one readable original each, compared by identity, never by dictionary.
        if ref.get("chat_id") != chat_id and not _recorded_row(drive, row, recorded):
            return {}
        # System/skill injections and a place participant cannot become owner authority merely by
        # retaining an inbound-looking row or a copied owner reference (``owner_words.owner_row``).
        from ouroboros.owner_words import owner_row

        if forwarded_row(row) or not owner_row(row, drive):
            return {}
        # Canonicalize selectors to the actual row so omitting a client id or
        # adding caller fields cannot turn one owner message into two grants.
        actual_ref = build_owner_message_ref(chat_id=_row_chat_id(row),
            client_message_id=row.get("client_message_id"), ts=row["ts"], text=row["text"])
        return {"kind": kind, "ref": actual_ref, "ts": row["ts"], "text": row["text"],
                "attachments": list(row.get("attachments") or [])}
    if not task_id or source.get("task_id") != task_id:
        return {}
    if kind == "quiz":
        from ouroboros.owner_quiz import late_answer_owner_text, recorded_answer_frame

        row = answered_quiz_block(drive, task_id, source.get("quiz_id"))
        if not row:
            return {}
        return {"kind": kind, "task_id": task_id, "quiz_id": row["quiz_id"],
                "request_id": row["request_id"], "ts": row.get("answered_at"), "text": late_answer_owner_text(row),
                "question_frame": recorded_answer_frame(row, asker=task_id, reader=task_id)}  # its own card
    if kind == "mailbox":
        from ouroboros.owner_mailbox import KIND_OWNER_TEXT, drain_owner_entries

        roots = dict.fromkeys((Path(ctx.drive_root), drive))
        for root in roots:
            for row in drain_owner_entries(root, task_id, include_acknowledged=True):
                if row.get("msg_id") == source.get("msg_id") and row.get("kind") == KIND_OWNER_TEXT and not forwarded_row(row):
                    return {"kind": kind, "task_id": task_id, "msg_id": row["msg_id"],
                            "ts": row["ts"], "text": row["text"]}
    return {}


def _retained_start_quote(root: pathlib.Path, drafter: str, address: str) -> Optional[dict]:
    """A drafter's exact addressed relay can outlive the room row, including a quote made from a carried field."""
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import KIND_RELAY, owner_row_address
    from ouroboros.task_custody import own_child_drives
    from ouroboros.task_store import read_document

    held = ((read_document(root, drafter) or {}).get("held_owner_messages") or {}).get(address)
    if isinstance(held, dict) and owner_row_address(held) == address:
        return held
    for drive in [root, *own_child_drives(root, drafter)]:
        for entry in drain_owner_entries(drive, drafter, include_acknowledged=True, kinds={KIND_RELAY}):
            if not entry.get("host_carried"):
                for quoted in entry.get("owner_rows") or []:
                    if isinstance(quoted, dict) and owner_row_address(quoted) == address:
                        return quoted
    return None


def start_answer_source(card: dict, row: dict) -> Optional[str]:
    """The type the accepted answer proves, including any citation carried on the answer."""
    from ouroboros.answer_facts import OWNER_PRESS, answer_source
    from ouroboros.chronicle_quotes import quote_in
    from ouroboros.owner_quiz import late_answer_owner_text

    words = row["content"]
    if late_answer_owner_text(card) != words:
        return None
    source = answer_source(card)
    if "cited" in row or row.get("basis") == "cited":
        cite = row.get("cited")
        if not isinstance(cite, str) or not cite.strip() or row.get("basis") != "cited":
            return None
        if source == OWNER_PRESS:
            if cite.strip() != str(card["options"][card["answered_index"]]).strip():
                return None
        elif not quote_in(cite, words):
            return None
    return source


def start_answer(root: pathlib.Path, task_id: str, row: dict, drafter: str) -> Optional[dict]:
    """Read a relay by its exact chat address, or a direct answer by its asker's delivery."""
    from ouroboros.answer_facts import AFTER_ANSWER, accepted_answer_stamp, answer_source, answered_card, answered_card_reply, row_source, with_answer_limits
    from ouroboros.chat_chain import resolve_row
    from ouroboros.chat_uploads import answer_evidence
    from ouroboros.owner_relay import owner_row_identity, quotable_owner_row
    from ouroboros.owner_words import answered_card_source
    from ouroboros.question_answers import answer_message_id
    from ouroboros.store import StoreError

    asker, quiz_id, words, msg_id = (row.get(key) for key in ("source_task_id", "quiz_id", "content", "msg_id"))
    if not isinstance(msg_id, str) or not isinstance(words, str):
        return None
    physical = row.get("row_sha256")
    if msg_id.startswith("row:"):
        source_root = row.get("relay_source_root") or root
        try:
            quoted, _ = resolve_row(source_root, msg_id)
            quoted = quoted or _retained_start_quote(root, drafter, msg_id)
        except (StoreError, OSError, ValueError, TypeError):
            return None
        if not quoted or not quotable_owner_row(quoted, source_root) or row_source(quoted, "owner_mailbox", source_root) != row["source"]:
            return None
        if physical and physical != owner_row_identity(quoted)["row_sha256"]:
            return None
        block, asker = answered_card_source(quoted, source_root)
        quiz_id = (block or {}).get("quiz_id")
        if not block and isinstance(carried := quoted.get("corpus_answer"), dict):
            asker, quiz_id = carried.get("source_task_id"), carried.get("quiz_id")
            block = answered_quiz_block(source_root, asker, quiz_id) if asker and quiz_id else {}
            if (not block or answer_source(block) != row["source"]
                    or not same_answered_card_reply(carried.get("reply_to"), answered_card_reply(block, asker), asker)):
                return None
    else:
        if not all(isinstance(x, str) and x.strip() for x in (asker, quiz_id, msg_id)) or asker == task_id:
            return None
        from ouroboros.task_store import read_document

        try:
            document = read_document(root, asker)
        except (StoreError, OSError, ValueError, TypeError):
            return None
        if not isinstance(document, dict) or not isinstance(quizzes := document.get("owner_quiz"), dict):
            return None
        if quiz_id in quizzes:
            block = _valid_answered_quiz_block(quizzes.get(quiz_id))
            if not block:
                return None
            delivery = block.get("delivery") if isinstance(block.get("delivery"), dict) else {}
            if msg_id not in (answer_message_id(asker, quiz_id), delivery.get("msg_id")):
                return None
            if physical not in (None, ""):
                answer_row = delivery.get("answer_row")
                if (not isinstance(answer_row, dict) or not answer_row
                        or physical != owner_row_identity(answer_row)["row_sha256"]):
                    return None
        else:
            try:
                block, history_row = _recorded_answered_quiz(root, asker, quiz_id)
            except (StoreError, OSError, ValueError, TypeError):
                return None
            if not block or msg_id != answer_message_id(asker, quiz_id):
                return None
            if physical not in (None, "") and (not isinstance(history_row, dict)
                                                or physical != owner_row_identity(history_row)["row_sha256"]):
                return None
    card, reply, told = answered_card(block, words), answered_card_reply(block, asker), row.get("reply_to")
    if isinstance(told, dict) and told.get("address") == msg_id:  # cited by its row (``owner_citation``), it names that row
        told = {**told, "address": reply.get("address")}
    if (not card or not asker or not quiz_id or row.get("source_task_id", asker) != asker
            or row.get("quiz_id", quiz_id) != quiz_id
            or "reply_to" in row and not same_answered_card_reply(told, reply, asker)):
        return None
    if (source := start_answer_source(card, row)) is None:
        return None
    files = answer_evidence(block.get("attachments"))  # the winner's own record, never the carried row's refs
    answer = {"source": source, "content": words, "msg_id": msg_id, "source_task_id": asker,
              **({"attachments": files} if files else {}),
              **{key: row[key] for key in ("basis", "cited", "row_sha256", "relay_source_root") if row.get(key)},
              "quiz_id": quiz_id, "card": card, **accepted_answer_stamp(card),
              # the card as the answer's reply target, so the answer's own waiting-period restrictions gate and
              # render for every later reader (Continue's work order and seeded corpus), not only the relay's
              **({"reply_to": reply} if reply else {}),
              **({"request_id": block["request_id"]} if block.get("request_id") else {})}
    return with_answer_limits(answer, row.get(AFTER_ANSWER))


def start_citations(rows: list) -> tuple[list, dict]:
    """Fold an older citation's display address into the unique native quiz row it names.
    The native row still has to prove its delivery or relay in start_answer."""
    from ouroboros.chronicle_quotes import quote_in
    from ouroboros.owner_words import row_ref

    rows = [dict(row) if isinstance(row, dict) else row for row in rows]
    native = [row for row in rows if isinstance(row, dict) and row.get("source") == "owner_quiz_answer"
              and row.get("source_task_id") and row.get("quiz_id") and isinstance(row.get("msg_id"), str)]
    kept, aliases = [], {}
    for row in rows:
        if (isinstance(row, dict) and row.get("source") == "owner_quiz_answer" and row.get("basis") == "cited"
                and row.get("carried") is True and isinstance(row.get("cited"), str) and row["cited"].strip()
                and isinstance(row.get("content"), str) and quote_in(row["cited"], row["content"])
                and set(row) <= {"source", "content", "msg_id", "cited", "basis", "carried"}):
            matches = [item for item in native if row_ref(item) == row.get("msg_id")]
            if len(matches) == 1 and matches[0].get("content") == row["content"]:
                matches[0].update(basis="cited", cited=row["cited"])
                aliases[row["msg_id"]] = (row["content"], True)
                continue
        kept.append(row)
    return kept, aliases
