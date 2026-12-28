"""How an answered card reads to every reader: my human's press is an act, their words are theirs.

The option's text belongs to its author, including ``host_written_card``. A wordless choice is ``OWNER_PRESS``:
counted, owed a reply, carried to descendants and read by Safety, never the owner's words. The bubble's
``{n}. {label}`` is display. Typed words stay verbatim; ``last_own_words`` names earlier words by time and address.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping, Optional

OWNER_PRESS = "owner_press"
OWNER_CARD_INPUT = "owner_card_input"  # retired submission: the input still reached this work, its words are unknown
OWNER_FORWARD = "owner_forward"  # an act too: my human forwarded a message, and its words are whoever wrote them
# How the line over a carried row begins and what stands under it: for its writer and for the texts that promise it.
QUOTE_HEADINGS = {"": ("Owner words quoted verbatim", "their words, with call speech marked as recognized by a program"),
                  OWNER_PRESS: ("Owner card press", "an option they pressed"),
                  OWNER_CARD_INPUT: ("Owner card input", "a card they submitted, its typed words unknown"),
                  OWNER_FORWARD: ("Owner forward", "a message they forwarded, under the host's line naming its writer")}
# Saved work orders are proved by these bytes, so a forward, whose line explains itself, is not named among them.
QUOTE_LINES = "{}, {} or {}".format(*(f'"[{heading}" ({under})' for kind, (heading, under) in QUOTE_HEADINGS.items() if kind != OWNER_FORWARD))
AFTER_ANSWER = "post_answer_owner_context"  # restrictive evidence, never a corpus entry of its own
ANSWER_INTERVAL = "_update_quiz_post_answer"  # one captured interval, in both the task record and a working checkpoint
WAITING_ANSWER_SEQ = "_update_quiz_opening_seq"
ANSWER_ACCEPTED_AT = "answer_accepted_at"  # distinct from the physical delivery row's ts
ANSWER_SUBMISSION = "answer_submission"  # exact living-card request identity, not a card's title or values
REBUILT_ANSWER_STAMP = "_owner_corpus_answer_clock"  # passive facts, not part of a rebuilt quote's address
PROGRAM_CARD_AUTHOR = "Host program"
_RECORDED_CARD_TEXT = "text from the recorded card"


def accepted_answer_stamp(block, *, retained=False):
    """An accepted clock or its retained projection, with a living submission's identity when known."""
    from ouroboros.deadline_utils import parse_deadline_ts
    block = _mapping(block)
    at = block.get(ANSWER_ACCEPTED_AT if retained else "answered_at")
    stamp = {ANSWER_ACCEPTED_AT: at} if isinstance(at, str) and parse_deadline_ts(at) is not None else {}
    from ouroboros.chat_chain import _FULL_DIGEST
    if retained and isinstance(token := block.get(ANSWER_SUBMISSION), str) and _FULL_DIGEST.fullmatch(token):
        stamp[ANSWER_SUBMISSION] = token
    return stamp


def waiting_answer_binding(task_id, metadata, origin):
    """The task's one accepted opening, not a permission to look up another conversation."""
    return {"task_id": task_id, "origin": origin, "seq": metadata[WAITING_ANSWER_SEQ]}


def continued_answer_metadata(result, task_id, metadata, gaps):
    """Use the predecessor's own captured first interval even when terminal review evidence was never written."""
    from ouroboros.schedule_contract import local_quiz_opening_metadata
    metadata = local_quiz_opening_metadata(metadata)
    if WAITING_ANSWER_SEQ not in metadata:
        return metadata
    origin = result.get("origin_message_ref") or metadata.get("origin_message_ref")
    binding = waiting_answer_binding(task_id, metadata, origin)
    retained = _mapping(result.get(ANSWER_INTERVAL))
    from ouroboros.owner_quiz import late_answer_ref

    late = metadata.get("late_answer")
    if (not (late_answer_ref(late) or {}).get("answer_snapshot") or retained.get("binding") != binding
            or not isinstance(rows := retained.get("rows"), list)):
        gaps.append("post_answer_owner_context_unavailable")
        return metadata
    return {**metadata, "origin_message_ref": origin, "late_answer": {**late, AFTER_ANSWER: rows}}


def waiting_answer_context(metadata, *groups):
    """Read the local verified interval and previously attached copies of accepted answers."""
    from ouroboros.schedule_contract import local_quiz_opening_metadata
    kept = _local_post_answer_context(local_quiz_opening_metadata(metadata))
    for group in groups:
        for row in group if isinstance(group, (list, tuple)) else ():
            if not isinstance(row, Mapping) or str(row.get("carrier") or "").startswith("went to "):
                continue
            carriage = _mapping(row.get("carried"))
            if any(carriage.get(key) for key in ("went_to", "delivery_unconfirmed", "enrich")):
                continue
            kept.extend(answer_limits(row.get(AFTER_ANSWER), row))
    return list({(row["source_task_id"], row["after_quiz"], row["row_sha256"]): row for row in kept}.values())


def _local_post_answer_context(metadata):
    """Normalize the waiting turn's own host-verified interval."""
    from ouroboros.chat_chain import _FULL_DIGEST, format_address
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.owner_quiz import accepted_telegram_surface, late_answer_ref

    raw = metadata.get("late_answer")
    if not (answer := (late_answer_ref(raw) or {}).get("answer_snapshot")):
        return []
    chat, rows = _mapping(metadata.get("origin_message_ref")).get("chat_id"), raw.get(AFTER_ANSWER)
    rooms = {str(chat), accepted_telegram_surface(answer["quiz"]).get("conversation_id")}
    seen, kept = set(), []
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, Mapping) or type(row.get("chat_id")) is not int or (
                str(row["chat_id"]) not in rooms and not (type(chat) is int and row.get("answer_room") == chat)):
            continue
        text, ts, digest = (row.get(key) for key in ("text", "ts", "row_sha256"))
        if not (isinstance(text, str) and text.strip() and isinstance(ts, str) and parse_deadline_ts(ts)
                and isinstance(digest, str) and _FULL_DIGEST.fullmatch(digest) and digest not in seen):
            continue
        seen.add(digest)
        kept.append({"source": AFTER_ANSWER, "content": text, "ts": ts,
                     "msg_id": format_address(dict(row)), "after_quiz": answer["quiz"]["quiz_id"],
                     "source_task_id": answer["task_id"], "row_sha256": digest,
                     **{key: row[key] for key in ("reply_to", "reply_citation") if row.get(key)}})
    return kept


def answer_limits(rows, answer):
    """Only the typed waiting interval attached to this answer, not the holder's other context."""
    if not isinstance(rows, list) or not rows:
        return []
    from ouroboros.chat_chain import _FULL_DIGEST
    from ouroboros.owner_quiz import late_answer_ref

    late = late_answer_ref(answer.get("late_answer")) or {}
    stored = answer.get("answer_input") or answer.get("corpus_answer")
    fact = stored if isinstance(stored, Mapping) else answer
    reply = answer.get("reply_to") if isinstance(answer.get("reply_to"), Mapping) else {}
    if not (late.get("answer_snapshot") or fact is not answer or is_answered_card(reply)):
        return []
    task_id, quiz_id = (late.get("task_id") or fact.get("source_task_id"), late.get("quiz_id") or fact.get("quiz_id"))
    address = fact.get("reply_address") or reply.get("address")
    return list({row["row_sha256"]: row for row in rows if isinstance(row, dict) and row.get("source") == AFTER_ANSWER
            and isinstance(row.get("row_sha256"), str) and _FULL_DIGEST.fullmatch(row["row_sha256"])
            and isinstance(row.get("content"), str) and row["content"].strip()
            and isinstance(row.get("msg_id"), str) and isinstance(row.get("ts"), str)
            and row.get("source_task_id") and row.get("after_quiz") and (
                (row["source_task_id"], row["after_quiz"]) == (task_id, quiz_id)
                or address == f"quiz {row['after_quiz']} of task {row['source_task_id']}")}.values())


def with_answer_limits(row, rows):
    """A copy of an actual answer takes only its own restrictions. Its words and identity stay unchanged."""
    if row is None:
        return None
    kept = answer_limits(row.get(AFTER_ANSWER), row)
    added = answer_limits(rows, row)
    return {**row, AFTER_ANSWER: list({item["row_sha256"]: item for item in kept + added}.values())} if added else row


def answer_limits_text(answer):
    lines = []
    for row in answer_limits(answer.get(AFTER_ANSWER), answer):
        target = _mapping(row.get("reply_to")).get("address")
        citation = row.get("reply_citation") or (f"[Reply to {target}; citation only]" if target else "")
        lines.extend(filter(None, (f"{row['ts']} · {row['msg_id']}\n{row['content']}", citation)))
    return ("[Host record: owner's words while this answer waited; reconsider that answer with these restrictions. "
            "They are not a new permission or a separate request in this work.]\n" + "\n".join(lines)) if lines else ""


def continued_card_lines(row: Mapping[str, Any]) -> list[str]:
    """One answered card for the successor: its question and the owner's act/words. A retained card names the asking
    task but may not distinguish its labels from the program's (``option_answer`` reads the recorded choice)."""
    from ouroboros.owner_source import continued_card_reply

    card = _mapping(row.get("card"))
    options = card.get("options") if isinstance(card.get("options"), list) else []
    index, comment = card.get("answered_index"), str(card.get("comment") or "")
    answer = (option_answer({**card, "reply_to": continued_card_reply(row)}, index, comment, model_input=True) if type(index) is int
              else f"The owner wrote (verbatim): {comment}" if comment.strip()
              else "The owner answered with an attachment and no words, without choosing an offered option"
              if row.get("attachments") and not str(row.get("content") or "").strip()
              else f"The owner answered (verbatim): {row.get('content') or ''}")
    answer += f"\n  {part}" if (part := quoted_part(card)) else ""
    return [f"- Card {card.get('quiz_id') or row.get('quiz_id')} of task {row.get('source_task_id')}, "
            f"asked {card.get('asked_at') or 'at an unrecorded time'}: {card.get('question')}",
            f"  Options: {'; '.join(f'{n}. {label}' for n, label in enumerate(options, 1)) or 'none recorded'}",
            f"  {answer} (answered {card.get('answered_at') or 'at an unrecorded time'})."]


def rebuilt_card_frame(card: dict, carried: dict) -> str:
    """Model-visible frame of a rebuilt card: reference body with its provenance note, then this submission's choice."""
    frame = f"{card.get('author')}: {card['text']}"
    if card.get("note"):
        frame += f"\n[Host note: {card['note']}]"
    if pressed := card.get("pressed_label"):
        source = carried.get("source")
        asker = carried.get("source_task_id")
        frame += "\n" + (press_record(pressed, asker, card=card) if source == "owner_press" and not entry_unrecorded(source, card)
                         else pressed_option_record(pressed, asker))
    return frame


def is_card_input_row(row: Mapping[str, Any]) -> bool:
    return (row.get("source") in (OWNER_PRESS, OWNER_CARD_INPUT, "owner_quiz_answer")
            or bool(row.get("quiz_id") or _mapping(row.get("reply_to")).get("card_id")))


def answer_input_view(item: Mapping, target: Mapping, shown: str) -> dict:
    """The accepted answer's reader-independent fields, without the question body."""
    return {**({"shown": shown} if item["source"] == OWNER_PRESS else {}),
            "reply_address": target.get("address", ""),
            **{key: item[key] for key in ("source_task_id", "quiz_id") if item.get(key)},
            **{key: target[key] for key in ("card_id", "pressed_label", "submitted_values", "entered_fields", "form") if key in target}}


def pressed_index(block: Any) -> Optional[int]:
    """The option index an answered card records, else None (an own answer, a secret request, no record)."""
    if not isinstance(block, Mapping) or block.get("secret_request"):
        return None
    index = block.get("answered_index")
    return index if type(index) is int else None


def wordless_press(block: Any) -> bool:
    """My human pressed an offered option and wrote nothing beside it."""
    return pressed_index(block) is not None and not str(block.get("comment") or "").strip()


def text_owner(asker: Any, reader: Any = "") -> str:
    """Whose text a card's label is, for this reader: "your text" only to the task that asked."""
    asker = str(asker or "")
    if asker and str(reader or "") == asker:
        return "your text"
    return f"the text of task {asker}" if asker else "the asking task's text"


def option_answer(block: Mapping[str, Any], index: int, comment: Any, *, asker: Any = "", reader: Any = "",
                  model_input: bool = False, words_reference: str = "") -> str:
    """Describe the press apart from any typed words; live input adds the selected detail and attributes host cards.
    A ``words_reference`` points to the exact comment already shown. The stored form keeps its historical wording."""
    n, comment = index + 1, str(comment or "")
    wrote = f"wrote words beside it. {words_reference}" if words_reference else f"wrote: {comment}"
    if (not isinstance(options := block.get("options"), list) or not 0 <= index < len(options)
            or model_input and not (isinstance(options[index], str) and options[index].strip())):
        return f"The owner pressed option {n}, whose label is not recorded, and " + (wrote if comment.strip() else "wrote no words.")
    program = model_input and _program_card(block)
    whose = ("the program's text" if program else _RECORDED_CARD_TEXT
             if model_input and not asker else text_owner(asker, reader))
    detail = details[index] if isinstance(details := block.get("option_details"), list) and index < len(details) else ""
    also = (f", as is its detail «{detail}»" if (not model_input or isinstance(details, list)
            and isinstance(detail, str) and len(details) == len(options)) and str(detail).strip() else "")
    if comment.strip():
        return f"The owner pressed option {n} («{options[index]}», {whose}{also if model_input else ''}) and {wrote}"
    asked = "you asked" if whose == "your text" else "the question was asked" if program or model_input and not asker else "it asked"
    return (f"The owner pressed option {n} and wrote no words. The label «{options[index]}» is {whose}{also}, "
            f"from when {asked} ({block.get('asked_at') or 'time not recorded'}).")


def quoted_part(block: Any) -> str:
    """The host's line for the part of the card that my human's answer quotes, "" for none: what "this" in their words points
    at. One line, the same for every reader. It "quotes", never "selects": beside a pressed option that reads as a choice."""
    text = _mapping(_mapping(block).get("reply_excerpt")).get("text")
    return (f"(host record: the owner's Reply quotes this part of the card, as their client reports it: "
            f"{json.dumps(text, ensure_ascii=False)})" if isinstance(text, str) and text.strip() else "")


def card_label_fact(author: Any = "") -> str:
    """The card-input frame's sentence for a press with no values typed (``author``: the task that showed the card,
    when the reader is another task)."""
    return f"The label is {f'the text of task {author}' if author else 'your text'}; no words of their own."


def card_values_fact(values: Mapping, entered: Any) -> str:
    """Which fields the press records as independently entered, beside all its submitted data."""
    if not isinstance(entered, (list, tuple)):
        return "Which of these values the owner typed is not recorded."
    names = [name for name in entered if isinstance(name, str) and name in values
             and submitted_texts({name: values[name]})]
    if not names:
        return "No quotable form text was recorded; all submitted values are data."
    return (f"Fields recorded as independently entered: {', '.join(names)}. Only those fields can supply the owner's "
            "words; all submitted values are kept as data.")


def unrecorded_entry_text(label: Any = "", recorded: Any = "", *, form: Any = True) -> str:
    """The host's account of a living form's submission whose press did not record which fields were typed (an older
    page or an older record, #3769): neither their words nor a press without words. ``recorded``: the submission's
    text as an older record kept it, shown as data when its values were not kept apart. ``form=None``: an older
    snapshot that cannot tell an empty form from a button (``card_store.press_snapshot``), so neither is claimed."""
    press = f"Card input received: «{label}» pressed" if str(label or "") else "Card input received"
    if str(recorded or "").strip():
        return f"{press}; whether any of its values was typed is not recorded. The submission as recorded:\n{recorded}"
    if form is None:
        return f"{press}; whether it submitted a form is not recorded."
    return f"{press} with the values recorded beside it; whether any of them was typed is not recorded."


def unavailable_submission(recorded: Any = "") -> str:
    """The host's account of a card input whose accepted submission its store no longer holds: the row's own text (a
    mailbox frame or a chat bubble, display only), when it has one, stays whole beside it as data, never as words."""
    recorded = str(recorded or "")
    return "Card input received. Its submission is unavailable." + (
        f" The input as recorded:\n{recorded}" if recorded.strip() else "")


def _card_fields(item: Mapping) -> Mapping:
    return _mapping(item.get("reply_to")) or item


def has_living_card(item: Mapping) -> bool:
    return bool(_card_fields(item).get("card_id"))


def has_form_values(item: Mapping) -> bool:
    card = _card_fields(item)
    return bool(card.get("card_id")) and isinstance(card.get("submitted_values"), Mapping)


def form_reading_adds_facts(kept: Mapping, later: Mapping) -> bool:
    """A fuller living-card snapshot, only after the caller has bound both readings to one accepted input."""
    before, after = _card_fields(kept), _card_fields(later)
    if not after.get("card_id") or before.get("card_id") not in (None, "", after["card_id"]):
        return False
    for keys in (("address", "reply_address"), ("pressed_label", "pressed")):
        old = before.get(keys[0]) or before.get(keys[1])
        new = after.get(keys[0]) or after.get(keys[1])
        if old and new and old != new:
            return False
    old_values, new_values = before.get("submitted_values"), after.get("submitted_values")
    have_values = isinstance(old_values, Mapping)
    old_source, new_source = kept.get("source"), later.get("source")
    if after.get("form") is False:
        # Only an explicit accepted button can complete an otherwise unclassified living-card reading.
        return (new_source == OWNER_PRESS and not have_values and new_values is None
                and before.get("form") is None and not kept.get("quiz_id")
                and (old_source in (None, OWNER_CARD_INPUT) or entry_unrecorded(old_source, before)))
    if before.get("form") is False:
        return False
    if not isinstance(new_values, Mapping):
        # An exact first reading can identify the submission without identifying its control or wording.
        return (new_source == OWNER_CARD_INPUT and not before.get("card_id") and not have_values
                and not kept.get("quiz_id") and before.get("form") is None)
    if have_values and json.dumps(dict(old_values), sort_keys=True) != json.dumps(dict(new_values), sort_keys=True):
        return False
    old_fields, new_fields = before.get("entered_fields"), after.get("entered_fields")
    known = isinstance(new_fields, list)
    if known and new_source != ("owner_mailbox" if entered_texts(new_values, new_fields) else OWNER_PRESS):
        return False
    if not known and new_source != OWNER_CARD_INPUT:
        return False
    old_text, new_text = kept.get("content"), later.get("content")
    fills_text = not isinstance(old_text, str) and isinstance(new_text, str) and old_source == new_source
    fills_body = bool(not before.get("text") and after.get("text") and before.get("address") == after.get("address"))
    if isinstance(old_fields, list):
        return (known and old_fields == new_fields and old_source == new_source
                and not (isinstance(old_text, str) and isinstance(new_text, str) and old_text != new_text)
                and (not have_values or fills_text or fills_body))
    return known or not have_values or fills_text or fills_body


def preferred_form_reading(kept: Mapping, later: Mapping) -> dict:
    """Project two readings of the same bound input; the acceptance stamp can survive either wording."""
    from ouroboros.owner_source import same_answer_submission

    kept, later = unrecorded_entry_input(kept), unrecorded_entry_input(later)
    if not same_answer_submission(kept, later, bound=True):
        return kept
    stamp = {**accepted_answer_stamp(later, retained=True), **accepted_answer_stamp(kept, retained=True)}
    if not isinstance(later.get("content"), str) or not form_reading_adds_facts(kept, later):
        return {**kept, **stamp}
    fuller = merged_card_reply(_mapping(later.get("reply_to")), kept.get("reply_to"))
    return {**kept, **later, **stamp, **({"reply_to": fuller} if fuller else {})}


def selected_card_reading(item: Mapping | None, readings) -> dict:
    """Complete an accepted card reading from exact twins; the selected row keeps its own file evidence."""
    if not item:
        return {}  # no card fact on the ordinary-message path
    files = item.get("attachments")
    item = unrecorded_entry_input(item)
    keys = ("source", "content", "source_task_id", "quiz_id", "pressed", "reply_to", ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION)
    for row in readings:
        known = unrecorded_entry_input(row)
        if not isinstance(known.get("content"), str):
            continue
        if has_living_card(item) or has_living_card(known):
            item = preferred_form_reading(item, known)  # readings are exact twins
        elif item.get("source") == OWNER_CARD_INPUT and known.get("source") in (
                OWNER_PRESS, "owner_mailbox", "owner_quiz_answer"):
            item.update({key: known[key] for key in keys if key in known})
        elif known.get("quiz_id") and (known.get("source_task_id"), known["quiz_id"]) == (item.get("source_task_id"), item.get("quiz_id")):
            item = {**accepted_answer_stamp(known, retained=True), **item}
    return {**{key: item[key] for key in keys if key in item}, **({"attachments": files} if files else {})}


def opening_form_fields(original: Mapping, item: Mapping) -> dict | None:
    """The passive form fields of an already-bound opening, or None for its ordinary-answer path."""
    prior = {"source": original.get("input_source"), "content": original.get("words", original.get("content")),
             "reply_to": original.get("reply_to"), "quiz_id": original.get("quiz_id"),
             "source_task_id": original.get("source_task_id"), **accepted_answer_stamp(original, retained=True)}
    if not (has_living_card(prior) or has_living_card(item)
            or entry_unrecorded(prior["source"], prior["reply_to"])):
        return None
    reading = preferred_form_reading(prior, item)
    return {dest: reading[src] for dest, src in (("input_source", "source"), ("words", "content"),
                                                ("reply_to", "reply_to"), ("source_task_id", "source_task_id"),
                                                ("quiz_id", "quiz_id"))
            if reading.get(src) is not None} | accepted_answer_stamp(reading, retained=True)


def retained_reads_more(live: Mapping, saved: Mapping) -> bool:
    """Compare two readings of the same input. Forms retain fields; other answers retain their existing rule."""
    if has_living_card(live) or has_living_card(saved):
        return form_reading_adds_facts(unrecorded_entry_input(live), unrecorded_entry_input(saved))
    if live.get("source") != OWNER_CARD_INPUT or not saved.get("source"):
        return False
    return saved["source"] != OWNER_CARD_INPUT or bool(
        saved.get("submitted_values") and not _mapping(live.get("reply_to")).get("submitted_values"))


def entry_unrecorded(source: Any, card: Any) -> bool:
    """An older form described as words or as a wordless press without a typed-fields record."""
    if source == OWNER_CARD_INPUT or not isinstance(card, Mapping) or isinstance(card.get("entered_fields"), list):
        return False
    return isinstance(card.get("submitted_values"), Mapping) or bool(
        card.get("card_id") and (source != OWNER_PRESS or card.get("form") is not False))


def shown_words(source: Any, card: Any, text: Any) -> str:
    """What a reader shows as an input's words: ``text``, or for a form carried as words without its typed fields
    (``entry_unrecorded``) the host's account of it, its text kept as data only where no field kept its values."""
    if not entry_unrecorded(source, card):
        return str(text or "")
    values_kept = isinstance(card.get("submitted_values"), Mapping)
    return unrecorded_entry_text(card.get("pressed_label") or card.get("pressed"),
                                 "" if values_kept else card.get("shown", text),
                                 form=True if values_kept or card.get("form") is True else None)


def unrecorded_entry_input(typed: Mapping) -> dict:
    """A retained card fact (``source``, ``content``, ``card_id``, ``pressed``, ``submitted_values``) as the host can
    honestly read it: a living submission kept as words without its typed fields becomes an input whose words are
    unknown, its values still beside it as data (``shown_words``) and none of what its reading as words carried (their
    delivered ``words``, a ``cited`` basis, a writer's ``mail_kind``); any other fact as it is."""
    card = _mapping(typed.get("reply_to")) or typed
    if not entry_unrecorded(typed.get("source"), card):
        return dict(typed)
    kept = {key: value for key, value in typed.items() if key not in ("words", "basis", "cited", "mail_kind")}
    return {**kept, "source": OWNER_CARD_INPUT, "content": shown_words(typed.get("source"), card, typed.get("content"))}


def unrecorded_form_key(row: Mapping) -> tuple[Any, Any, str] | None:
    """Data to compare only after two readings already name one owner input; the host's notice alone omits it."""
    card = _card_fields(row)
    source = row.get("source")
    if (source != OWNER_CARD_INPUT and not entry_unrecorded(source, card)
            or isinstance(card.get("entered_fields"), list) or not isinstance(values := card.get("submitted_values"), Mapping)):
        return None
    return (card.get("card_id"), card.get("pressed_label") or card.get("pressed"),
            json.dumps(dict(values), sort_keys=True))


def flat_answer_view(fact: Mapping, source: Any, text: str, *, historical: bool = False) -> tuple[Any, str]:
    """Attribution and displayed body of an already bound answer; leave historical renderings byte-exact."""
    if historical:
        return source, text
    reading = unrecorded_entry_input({**fact, "source": source, "content": text})
    return reading["source"], reading["content"]


def fuller_reading(kept_source: Any, kept: Any, source: Any, fact: Mapping) -> bool:
    """Whether a later carrier's reading of one input (``source`` and its answer ``fact``) replaces the one kept: the
    kept has no answer fact, could not read the words where the later can, or lacks the values or typed fields the
    later records. A form carried as words without its typed fields (#3769) is a carrier's account, never a reading:
    it stands only where no answer fact was kept, and then as the host reads it (``unrecorded_entry_input``)."""
    if entry_unrecorded(source, fact):
        return kept is None
    prior, later = {**_mapping(kept), "source": kept_source}, {**fact, "source": source}
    if has_living_card(prior) or has_living_card(later):
        return form_reading_adds_facts(unrecorded_entry_input(prior), later)
    return (kept is None or kept_source == OWNER_CARD_INPUT and source != OWNER_CARD_INPUT
            or any(key in fact and key not in kept for key in ("submitted_values", "entered_fields")))


def press_record(shown: Any, asker: Any = "", *, who: str = "my human", card: Any = None) -> str:
    """The host's record of the act and its label. For a form, no quotable text does not imply no editing."""
    card = _mapping(card)
    wording = "; no quotable form text was recorded" if has_form_values(card) else " and wrote no words"
    reply = _card_fields(card)
    # A quiz Reply speaks for the label's authorship; a compact card knows only its publisher.
    unattributed = (reply.get("author") != f"Ouroboros, task {asker}" if is_answered_card(reply)
                    else card.get("quiz_id") and not reply.get("author") and card.get("state") != "answered")
    author = "the program's text" if _program_card(card) else _RECORDED_CARD_TEXT if unattributed else text_owner(asker)
    return f"(host record: {who} pressed «{shown}»{wording}; the label is {author})"


def pressed_option_record(shown: Any, asker: Any = "", *, who: str = "my human", author_unrecorded: bool = False) -> str:
    """Record a selected option beside any typed words. A flat quiz copy knows the label but may not know its author."""
    author = _RECORDED_CARD_TEXT if author_unrecorded else text_owner(asker)
    return f"(host record: {who} pressed «{shown}»; the label is {author})"


def answer_source(block: Any, words_source: str = "owner_quiz_answer") -> str:
    """The corpus label of an answer to the card ``block``: ``OWNER_PRESS`` for a press without words."""
    return OWNER_PRESS if wordless_press(block) else words_source


def recorded_reading(row: Mapping, kept: Any, root: Any) -> bool:
    """Whether the retained row ``kept`` holds a text an earlier reader recorded of this exact living-card row, under the
    identity its caller already matched: the row's own frame or forwarded bubble (sometimes trimmed at ingress), or, where
    ``kept`` names this submission's card and records nothing of it that differs (asker, label, values, typed fields),
    what a reader before #3769 made of it: its nonempty values joined, else its label (a proven button reads as it
    always did). A submission its store no longer holds agrees only with the host's own notice of that. A quiz answer or
    a rival's card never agrees, and an agreement adopts no text as words."""
    from ouroboros.card_store import owner_press_text

    if not (isinstance(row, Mapping) and isinstance(kept, Mapping)):
        return False
    from ouroboros.card_store import living_submission

    text, card, submission = kept.get("words", kept.get("content")), _mapping(kept.get("reply_to")), living_submission(row, root)
    if not (isinstance(text, str) and submission) or card.get("card_id") not in (None, submission[0]):
        return False
    card_id, asker, snap, _request = submission
    if row.get("kind") == "card_input" and row.get("text") == text:
        return True
    if snap is None:
        return kept.get("source") == OWNER_CARD_INPUT and text in (unavailable_submission(), unavailable_submission(row.get("text")))
    label, values = snap["label"], snap["values"]
    if row.get("card_press") and row.get("kind", "owner_text") == "owner_text" and row.get("text") == text:
        bubble = owner_press_text(snap.get("bubble_label") or label, values)
        return text in (bubble, bubble.strip())
    if (snap.get("form") is False or card.get("card_id") != card_id
            or kept.get("source_task_id") not in (None, "", asker) or card.get("pressed_label", label) != label
            or card.get("entered_fields") != snap.get("entered")
            or json.dumps(card.get("submitted_values", values), sort_keys=True) != json.dumps(values, sort_keys=True)):
        return False
    source = kept.get("source")
    if (source == OWNER_CARD_INPUT and snap.get("form") is None and card.get("form") is None
            and card.get("pressed_label") == label and "submitted_values" not in card):
        # A held twin can be compared after projection. Prove the two neutral readings of this exact old press.
        return text in (unrecorded_entry_text(label, form=None), unrecorded_entry_text(label, label, form=None))
    return source in ("owner_mailbox", OWNER_PRESS) and text == ("\n".join(submitted_texts(values)) or label)


def submitted_texts(values: Mapping) -> tuple[str, ...]:
    """Each nonempty field as submitted, including interior newlines and the JSON spelling of scalars."""
    return tuple(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                 for v in values.values() if v is not None and (not isinstance(v, str) or v.strip()))


def entered_texts(values: Mapping, entered: Any) -> tuple[str, ...]:
    """The submitted texts of only the fields recorded as independently entered (#3769).

    A selected or edited proposal is submitted data, never a verbatim quote from the owner. An older page or
    record without that field list keeps the values as data and does not establish their wording."""
    keep = {str(name) for name in entered if isinstance(name, str)} if isinstance(entered, (list, tuple, set)) else set()
    return submitted_texts({name: value for name, value in values.items() if name in keep})


def submitted_fields_line(target: Mapping) -> str:
    """A model-visible record of the field boundaries, separate from the body and question."""
    values = target.get("submitted_values") if isinstance(target, Mapping) else None
    if not isinstance(values, Mapping):
        return ""
    entered = target.get("entered_fields")
    recorded = json.dumps(entered, ensure_ascii=False) if isinstance(entered, list) else "not recorded"
    return f"[Host record: submitted fields (JSON): {json.dumps(values, ensure_ascii=False)}; independently entered fields: {recorded}]"


def submission_evidence_lines(row: Mapping, *, opening: bool = False, reply_sources: set | None = None) -> list[str]:
    """Files, submitted fields and the bound Reply beside the answer. A later quiz without a separate card view
    shows its retained question and choice here, under the card's address, without another source read."""
    from ouroboros.chat_uploads import retained_attachments_note
    from ouroboros.dialogue_provenance import program_reply_text

    target = _mapping(row.get("reply_to"))
    lines = list(filter(None, (retained_attachments_note(row.get("attachments")), submitted_fields_line(target))))
    if text := target.get("text"):
        address = str(target.get("address") or "")
        if opening and address.startswith(("quiz ", "card ")):
            lines += [f"Question from {target.get('author') or 'an unrecorded author'} ({address}):", text]
        elif is_answered_card(target) and not isinstance(row.get("card"), dict):
            lines += [f"Recorded card ({address}):", text]
    if quote := program_reply_text(target):
        lines.append(quote)
    if reply_sources is not None:
        from ouroboros.peer_letter_reply import continuation_source

        lines.extend(continuation_source(target, reply_sources))
    return lines


def word_spans(text: str, target: Mapping) -> tuple[str, ...]:
    """The separate fields one quotation can come from. A living card offers only fields recorded as independently
    entered (#3769). Kept and edited proposals, choices, and values without a field authorship record are visible
    as submitted data and provide no quotation."""
    values = target.get("submitted_values")
    if target.get("card_id") or isinstance(values, Mapping):
        return entered_texts(values, target.get("entered_fields")) if isinstance(values, Mapping) else ()
    return (text,)


def living_card_input(row: Any, root: Any = None, *, embedded_only: bool = False) -> dict:
    """The submitted values or wordless action and its card. Older mail may carry only the store identity; where its
    store no longer holds the submission, the row's own text stays whole beside the host's notice, as data. A
    snapshot's ``form`` is True for a form and False for a button; an older one without it tells neither apart, so
    such a press claims neither words nor their absence. ``embedded_only`` compares facts already in memory."""
    from ouroboros.card_store import late_press_ref, living_submission
    from ouroboros.owner_source import answer_submission_key

    if embedded_only:
        ref = late_press_ref(_mapping(row).get("card_press")) or {}
        submission = ((ref["card_id"], ref["task_id"], ref["submission"], ref["request_id"])
                      if "submission" in ref else None)
    else:
        submission = living_submission(row, root)
    if submission is None:
        return {}
    card_id, asker, snap, request = submission
    if snap is None:
        return {"source": OWNER_CARD_INPUT, "content": unavailable_submission(row.get("text"))}
    stamp = accepted_answer_stamp({"answered_at": snap.get("at")})
    if card_id and request:
        stamp[ANSWER_SUBMISSION] = answer_submission_key(card_id, request)
    label, values, entered = snap["label"], snap["values"], snap.get("entered")
    form = snap.get("form")
    recorded = isinstance(entered, list)  # the press named independently entered fields; [] may include edited proposals as data
    words = entered_texts(values, entered) if recorded else ()
    target = {"address": f"card {card_id} of task {asker}", "author": f"Ouroboros, task {asker}",
              "text": "\n".join(part for part in (snap["title"], snap.get("form_title"), label) if part),
              "pressed_label": label, "card_id": card_id, "form": form,
              **({"submitted_values": values} if form else {}),
              **({"entered_fields": [str(name) for name in entered]} if recorded else {})}
    if form is None or form and not recorded:
        # Neither an old form, even an empty or blank one, nor an old press that may have been one establishes whether
        # any field was typed.
        return {"source": OWNER_CARD_INPUT, "content": unrecorded_entry_text(label, form=form), "source_task_id": asker,
                **stamp, "reply_to": target}
    return {"source": "owner_mailbox" if words else OWNER_PRESS, "content": "\n".join(words) if words else label,
            "source_task_id": asker, **stamp, "reply_to": target}


def late_quiz_input(ref: Mapping, block: dict, words_source: str = "owner_mailbox") -> dict:
    """The corpus fact for one reading of a late answer, including an unavailable answer. A Reply's recorded files
    (``attachments``: stored refs, or why one never arrived) ride beside the words; a file alone has no words."""
    from ouroboros.chat_uploads import answer_evidence, stored_refs
    from ouroboros.owner_quiz import late_answer_owner_text

    content, files = late_answer_owner_text(block), stored_refs(block.get("attachments"))
    if not content and (block.get("answered_index") is not None or block.get("secret_request")
                        or block.get("secret_outcome") or not answer_evidence(files)):
        return {"source": OWNER_CARD_INPUT, "content": "Quiz answer received. Its accepted answer is unavailable."}
    pressed = late_answer_owner_text({**block, "comment": ""})
    return {"source": answer_source(block, words_source), "content": content, "source_task_id": ref["task_id"],
            "quiz_id": ref["quiz_id"], **accepted_answer_stamp(block), **({"pressed": pressed} if pressed else {}),
            "reply_to": answered_card_reply(block, ref["task_id"]), **({"attachments": files} if files else {})}


def card_input(row: Any, root: Any, words_source: str = "owner_mailbox") -> dict:
    """A living submission or a late quiz input as one corpus row, resolving its own source store."""
    from ouroboros.owner_quiz import late_answer_ref, resolved_late_quiz

    if isinstance(row, Mapping) and (ref := late_answer_ref(row.get("late_answer"))):
        return late_quiz_input(ref, resolved_late_quiz(root, ref), words_source)
    return living_card_input(row, root)


def carried_form_reading(row: Mapping) -> dict:
    """Read a rebuilt form without replacing the corpus_answer bytes that identify its historical row."""
    answer = {key: value for key, value in _mapping(row.get("corpus_answer")).items()
              if key not in (ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION)}
    rebuilt = row.get("_owner_corpus_rebuilt") is True
    stamp = accepted_answer_stamp(row.get(REBUILT_ANSWER_STAMP), retained=True) if rebuilt and answer else {}
    if rebuilt and (card := _mapping(row.get("_owner_corpus_card"))):
        # Known submission facts the relay kept beside this row: shown, never as the owner's entered words.
        return {**answer, **stamp, "source": OWNER_CARD_INPUT,
                "content": shown_words(answer.get("source"), card, row.get("text")), "reply_to": dict(card)}
    reply = _mapping(answer.get("reply_to"))
    source = answer.get("source")
    if has_living_card(answer) or entry_unrecorded(source, reply) or isinstance(reply.get("submitted_values"), Mapping):
        return unrecorded_entry_input({**answer, **stamp, "content": str(row.get("text") or "")})
    if (row.get("_owner_corpus_rebuilt") is True and not (answer.get("quiz_id") or reply)
            and (source == "owner_mailbox" or source == OWNER_PRESS and answer.get("source_task_id"))):
        # This answer envelope kept neither a quiz identity nor a living-card reply; its old source is a reading.
        return {"source": OWNER_CARD_INPUT, "content": unrecorded_entry_text(recorded=row.get("text")),
                **{key: answer[key] for key in ("source_task_id",) if key in answer}}
    return {**answer, **stamp, "content": str(row.get("text") or "")} if stamp and answer.get("quiz_id") else {}


def row_source(row: Any, words_source: str, root: Any = None) -> str:
    """The corpus label of a row of my human's that may answer a card (a quiz answer row, a late answer's own chat
    row or mailbox entry, a relayed row): ``OWNER_PRESS`` when its card records a press without words and the row
    shows exactly that press, ``owner_quiz_answer`` for a quiz answer row's words, else ``words_source``."""
    from ouroboros.owner_quiz import late_answer_owner_text
    from ouroboros.owner_relay import owner_text
    from ouroboros.presence_message_facts import owner_forward

    if isinstance(row, Mapping) and isinstance(answer := row.get("corpus_answer"), Mapping):
        if answer.get("source") in (OWNER_CARD_INPUT, OWNER_FORWARD, OWNER_PRESS, "owner_quiz_answer", "owner_mailbox", "initial_user", "origin_message"):
            return carried_form_reading(row).get("source", answer["source"])
    if submitted := card_input(row, root, words_source):
        return submitted["source"]
    block = answered_card_source(row)[0]
    if wordless_press(block) and owner_text(row) == late_answer_owner_text(block):
        return OWNER_PRESS
    return ("owner_quiz_answer" if isinstance(row, Mapping) and row.get("type") == "quiz_answer"
            else OWNER_FORWARD if owner_forward(row) else words_source)


def _submitted_words(submitted: Mapping) -> str:
    """Display an already-resolved card input without reading its receipt again."""
    return (press_record(submitted["content"], submitted["source_task_id"], card=submitted)
            if submitted["source"] == OWNER_PRESS else submitted["content"])


def row_words(row: Any, root: Any = None) -> str:
    """A held row's words as a quote shows them to a model: its text, or the host's record of a press without words."""
    from ouroboros.owner_relay import owner_text

    if submitted := card_input(row, root):
        return _submitted_words(submitted)
    reading = carried_form_reading(row) if isinstance(row, Mapping) else {}
    if reading and reading["source"] != OWNER_PRESS:
        return reading["content"]
    if reading.get("source") == OWNER_PRESS or row_source(row, "", root) == OWNER_PRESS:
        carried = row.get("corpus_answer") or {}
        if carried.get("rendered"):
            return owner_text(row)
        block, asker = answered_card_source(row, root) if not carried else (None, None)
        return press_record(owner_text(row), carried.get("source_task_id") or asker, card=reading or carried or block)
    return owner_text(row)


def card_answer_row(row: Mapping, *, root: Any = None) -> Mapping:
    """A chat row answering a living card as its reader shows it (``dialogue_provenance.dialogue_text``):
    the host's reading, then the form's fields by name, never the display bubble as the owner's words.
    A retained source root wins over the reader's root. The stored row, address and exact quote are untouched."""
    if row.get("direction") != "in" or not (row.get("card_press") or row.get("corpus_answer")):
        return row
    root = row.get("_owner_source_root") or root
    submitted = living_card_input(row, root)
    reading = submitted or carried_form_reading(row)
    if not reading:
        return row
    words = _submitted_words(submitted) if submitted else row_words(row, root)
    fields = submitted_fields_line(_mapping(reading.get("reply_to")))
    return {**row, "text": "\n".join(part for part in (words, fields) if part)}


def last_own_words(ctx: Any) -> str:
    """The host line naming my human's last own words in this run's corpus by time and address (the door's stamp for
    the opening message), or "" when the corpus holds none or does not record both for the last: never a guess."""
    from ouroboros.owner_words import OWNER_WORD_SOURCES, _dated_directives, _item_time, row_ref

    last = ("", "")
    for item, ts, reference, _door in _dated_directives(ctx):
        # A file sent without a caption stays an arrival in the corpus; it is not words of theirs.
        if (not item.get("carried") and item.get("source") in OWNER_WORD_SOURCES
                and not entry_unrecorded(item.get("source"), item.get("reply_to"))
                and str(item.get("content") or "").strip()):
            last = (ts or _item_time(item), reference or row_ref(item))
    return f"[Host fact: their last own words in this work: {last[0]} ({last[1]})]" if all(last) else ""


def mark_press_arrival(ctx: Any, message: dict) -> None:
    """Append the last local words known when this press arrived, before its first model send."""
    try:
        line = last_own_words(ctx)
    except Exception:
        logging.getLogger(__name__).warning("Could not read the last local owner words", exc_info=True)
        return
    if line:
        content = message["content"]
        message["content"] = ([*content, {"type": "text", "text": "\n" + line}] if isinstance(content, list)
                              else f"{content}\n{line}")


# What a successor reads of an answered card beside the owner's words (``answered_card``).
CARD_FIELDS = ("quiz_id", "question", "options", "option_details", "stake", "assumption", "host_facts", "materials",
               "answered_index", "comment", "reply_excerpt", "asked_at", "answered_at")


def answered_card(block: Any, words: str) -> dict[str, Any] | None:
    """What a successor reads of the card an owner answer replies to, or None.

    ``block`` must be an answered card whose recorded owner words are exactly ``words``.
    The selected fields ride beside the answer, never as owner words. A caller with the
    whole block can project its author; this compact view does not carry the offer fingerprint.
    """
    import copy

    from ouroboros.owner_quiz import STATE_ANSWERED, late_answer_owner_text

    if not (isinstance(block, dict) and not block.get("secret_request") and not block.get("secret_outcome")
            and block.get("state") == STATE_ANSWERED and late_answer_owner_text(block) == words):
        return None
    return {key: copy.deepcopy(block[key]) for key in CARD_FIELDS if key in block}


def answered_card_source(row: Any, root: Any = None) -> tuple:
    """``(block, asking task)`` of the card a row of my human's words answers, else ``(None, None)``: a relayed quiz row's
    ``quiz``, a live delivery's ``quiz_delivery`` snapshot, or a late answer's typed snapshot (``late_answer_ref``)."""
    row = row if isinstance(row, Mapping) else {}
    if row.get("type") == "quiz_answer":
        return row.get("quiz"), row.get("task_id")
    if isinstance(delivery := row.get("quiz_delivery"), Mapping) and delivery:
        return delivery.get("answer_snapshot"), delivery.get("task_id")
    from ouroboros.owner_quiz import late_answer_ref, resolved_late_quiz

    late = late_answer_ref(row.get("late_answer"))
    return (resolved_late_quiz(root, late) or None, late["task_id"]) if late else (None, None)


def answered_card_reply(block: Any, task_id: Any) -> dict[str, str]:
    """The card my human answered, as the message their answer replies to (a corpus row's ``reply_to``), or {}.

    The card's subject and pressed option ride beside the owner's answer, including a comment. A secret request has none."""
    block = block if isinstance(block, Mapping) else {}
    if block.get("secret_request") or not str(block.get("question") or "").strip():
        return {}
    options = block.get("options") if isinstance(block.get("options"), list) else []
    details = block.get("option_details") if isinstance(block.get("option_details"), list) else []
    lines = [str(block["question"]), *(f"{n}. {label}" + (f" ({details[n - 1]})" if n <= len(details) and str(
        details[n - 1]).strip() else "") for n, label in enumerate(options, 1))]
    lines += [f"{name}: {block[key]}" for key, name in (("stake", "Stake"), ("assumption", "If unanswered"),
                                                        ("host_facts", "Host facts")) if str(block.get(key) or "").strip()]
    materials = [f"{m.get('name')} (task {m.get('task_id') or task_id})" for m in block.get("materials") or []
                 if isinstance(m, Mapping) and m.get("name")]
    lines += [f"Materials: {', '.join(materials)}"] * bool(materials)
    if type(block.get("answered_index")) is int:
        lines.append(f"(host record: my human pressed option {block['answered_index'] + 1})")
    lines += [part] if (part := quoted_part(block)) else []
    return {"address": f"quiz {block.get('quiz_id')} of task {task_id}",
            "author": PROGRAM_CARD_AUTHOR if host_written_card(block) else f"Ouroboros, task {task_id}",
            "text": "\n".join(lines)}


def bound_card_facts(block: Any, asker: Any) -> dict[str, str]:
    """What an answer's own bound snapshot ``block`` gives beyond its card (``owner_quiz.answer_card_facts``: its times,
    return route and whether ``asker`` went on), under ``CARD_FACTS`` for its corpus row to keep beside the card it
    answers, never inside that row's ``reply_to``: a reader with neither the answer's chat row nor the asker's table
    still tells them. {} when the block is no card or gives none."""
    from ouroboros.delegated_owner_projection import CARD_FACTS
    from ouroboros.owner_quiz import answer_card_facts

    facts = answer_card_facts(block, str(asker or "")) if isinstance(block, dict) and answered_card_reply(block, asker) else ""
    return {CARD_FACTS: facts} if facts else {}


def is_answered_card(reply: Any) -> bool:
    """Whether a corpus row's ``reply_to`` is a card my human answered (``answered_card_reply``), not a chat message."""
    return isinstance(reply, Mapping) and str(reply.get("address") or "").startswith("quiz ")


def host_written_card(block: Any) -> bool:
    """Whether the host, not the asking task, wrote a card's question and labels, though the card is published
    under that task: a secret request (``secret_request``, kept on the card and on its chat row) or the confirmation
    to run a job once on a named computer (``computer_offer``: fingerprint on the task's card, neutral bool on
    the chat row only; ``owner_quiz.ComputerOffer``)."""
    return isinstance(block, Mapping) and bool(block.get("secret_request") or block.get("computer_offer"))


def _program_card(card: Any) -> bool:
    reply = _card_fields(_mapping(card))
    return host_written_card(card) or (is_answered_card(reply) and reply.get("author") == PROGRAM_CARD_AUTHOR)


def _card_words(row: Mapping[str, Any], quiz: Mapping[str, Any]) -> tuple[str, ...]:
    """A published card's question (its row's ``text`` when the card kept none), then each option's ``label``."""
    options = quiz.get("options") if isinstance(quiz.get("options"), list) else []
    return (str(quiz.get("question") or row.get("text") or ""),
            *(str(option.get("label") or "").strip() if isinstance(option, Mapping) else str(option)
              for option in options))


def question_text(row: Mapping[str, Any], quiz: Mapping[str, Any]) -> str:
    """A quiz card as text: question, each option's ``label`` and the recommendation. The card's id, the numbers
    and the recommendation are the host's rendering around the card's own words (``question_parts``)."""
    question, *labels = _card_words(row, quiz)
    recommended = quiz.get("recommended_index")
    if type(recommended) is not int and labels:
        recommended = next((index for index, option in enumerate(quiz["options"])
                            if isinstance(option, Mapping) and option.get("recommended") is True), None)
    listed = " ".join(f"({index}) {label}" for index, label in enumerate(labels, start=1))
    return (f"[question {str(quiz.get('quiz_id') or '').strip()}] {question} — options: {listed}"
            + (f"; recommended ({recommended + 1})" if type(recommended) is int else ""))


def question_parts(row: Mapping[str, Any], root: Any = None) -> tuple[str, ...] | None:
    """The asking task's own words on the quiz card a chat ``row`` published, one exact source per field
    (``chronicle_quotes``, ``memory_mark``): the question, then each option's ``label``.

    Known host authorship gives ``()``; a press remains my human's act, never their words. The row decides from
    ``secret_request`` or the bool ``computer_offer``; wording proves nothing. Only older unmarked rows need the
    task document under ``root``. A readable document can lack an evicted ordinary card (computer offers are kept).
    An absent or unreadable document gives ``None``: unknown authorship also leaves the last own words unknown."""
    quiz = _mapping(row.get("quiz"))
    if host_written_card(quiz):
        return ()
    if quiz.get("computer_offer") is False:
        return _card_words(row, quiz)
    if root is None or not row.get("task_id") or not quiz.get("quiz_id"):
        return None
    from ouroboros.store import StoreError
    from ouroboros.task_store import read_document

    try:
        document = read_document(root, str(row["task_id"]))
    except (StoreError, OSError, ValueError, TypeError):
        return None
    if not isinstance(document, Mapping):
        return None
    card = _mapping(document.get("owner_quiz")).get(str(quiz["quiz_id"]))
    return () if host_written_card(card) else _card_words(row, quiz)


# A living card keeps one address while its author revises it, so a body joined to a submission by that address alone
# (a helper's field, ``card_reference``; a quote rebuilt from it, ``owner_relay._pristine_form``) is a reference: its
# text, a label in it included, may be another revision's or another press's. A submission's own snapshot
# (``living_card_input``) and a quiz card (one record, ``answered_card_reply``) need no note.
CARD_REFERENCE_NOTE = ("reference text kept at this card's address: it may come from a different revision of the card, "
                       "and a label in it from another press; this submission's own fields are recorded separately "
                       "(pressed_label, submitted_values, entered_fields)")


def card_reference(fact: Mapping, body: Mapping) -> dict:
    """The card one submission answers as a field's reader is shown it, rejoined from its ``answer_input`` (``fact``):
    the body the field kept at its ``reply_address`` (none kept: its author and text stay empty, the address still names
    the card) beside this submission's own card id, label and values as the fact holds them; ``{}`` without an address.
    Only for showing, never stored: a row's identity covers its stored form (``owner_words._words_rows``,
    ``owner_relay._pristine_form``). A reader reads it through ``card_reference_view``."""
    if not (address := fact.get("reply_address")):
        return {}
    return {"address": address, "author": body.get("author") or "", "text": body.get("text") or "",
            **{key: fact[key] for key in ("card_id", "pressed_label", "submitted_values", "entered_fields", "form") if key in fact}}


def card_reference_view(target: Mapping) -> dict:
    """A card joined by its address (``card_reference``) as its readers see it: a living card's (its ``card_id``) with
    ``CARD_REFERENCE_NOTE`` beside the body it shows; a quiz card's, or one without a body, as it is."""
    return {**target, "note": CARD_REFERENCE_NOTE} if target.get("card_id") and target.get("text") else dict(target)


def merged_card_reply(shown: Any, later: Any) -> dict[str, Any] | None:
    """When ``later`` is a fuller copy of the same living-card reply as ``shown`` (matching ``address`` and
    ``card_id``) and supplies a missing body, return ``shown`` with just the missing body and provenance fields."""
    shown, later = _mapping(shown), _mapping(later)
    if (later.get("address") and shown.get("address") == later["address"]
            and shown.get("card_id") and shown["card_id"] == later.get("card_id")
            and later.get("text") and not shown.get("text")):
        return {**shown, **{k: later[k] for k in ("author", "text", "note") if later.get(k) and not shown.get(k)}}
    return None


def qualify_reconstructed_card_reference(row: Any, kept: Mapping[str, dict[str, Any]]) -> None:
    """Qualify a pre-update saved carried directive's card body in ``kept`` only from a matching already-delivered
    reconstructed held row (``corpus_answer`` without direct card snapshot fields): no history lookup, and never
    mark a direct snapshot, a context (``went_to``) row, or an unrelated legacy row."""
    if not isinstance(row, Mapping):
        return
    carried_answer = _mapping(row.get("corpus_answer"))
    if (_mapping(row.get("carried")).get("went_to") or not carried_answer
            or row.get("kind") == "card_input"
            or any(row.get(k) for k in ("card_press", "card_delivery", "late_answer"))):
        return
    from ouroboros.owner_relay import owner_row_address, owner_row_identity

    digest = owner_row_identity(row)["row_sha256"]
    listed = kept.get(f"row-sha256:{digest}")
    if listed is None:
        candidate = kept.get(owner_row_address(row))
        if candidate is not None and not candidate.get("row_sha256"):
            listed = candidate
    ref_card = card_reference_view(_mapping(carried_answer.get("reply_to")))
    shown = _mapping((listed or {}).get("reply_to"))
    if (listed is not None and listed.get("carried") and not listed.get("mail_kind")
            and shown.get("text") and not shown.get("note") and ref_card.get("note")
            and shown.get("address") == ref_card.get("address")
            and shown.get("card_id") and shown["card_id"] == ref_card.get("card_id")):
        listed["reply_to"] = {**shown, "note": ref_card["note"]}


def retained_card_input(row: Mapping, root: Any) -> dict:
    """An accepted physical card row as an input. Only its own record can interpret the display text."""
    if item := card_input(row, root) or carried_form_reading(row):
        return item
    from ouroboros.chat_uploads import answer_evidence
    from ouroboros.owner_quiz import late_answer_owner_text
    from ouroboros.owner_relay import owner_text

    block, asker = answered_card_source(row, root)
    if asker and isinstance(block, dict):
        words = (late_answer_owner_text(block) if row.get("type") == "quiz_answer"
                 and row.get("source") in (None, "", "owner_quiz_answer")
                 and row.get("direction") == "system" else owner_text(row))
        if (card := answered_card(block, words)) and card.get("quiz_id"):
            files = answer_evidence(block.get("attachments"))
            return late_quiz_input({"task_id": asker, "quiz_id": card["quiz_id"]}, {**block, "attachments": files},
                                   "owner_quiz_answer")
    if isinstance(block, Mapping) or row.get("type") == "quiz_answer":
        return {"source": OWNER_CARD_INPUT, "content": "Quiz answer received. Its accepted answer is unavailable."}
    return {}


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def same_form_citation(prior: Mapping, row: Mapping) -> bool:
    """Attach a field citation only to its own identified submission, with the same recorded field boundaries and the
    same record of which fields were typed (``entered_fields``: absent, ``[]`` and a list are three different facts)."""
    from ouroboros.chronicle_quotes import quote_in

    target = _mapping(prior.get("reply_to"))
    cited_target = _mapping(row.get("reply_to"))
    if (row.get("source") != "owner_mailbox" or not target.get("card_id")
            or target["card_id"] != cited_target.get("card_id")
            or prior.get("source_task_id") != row.get("source_task_id")
            or any(target.get(key) != cited_target.get(key) for key in ("submitted_values", "entered_fields"))):
        return False
    if not (prior.get("msg_id") or prior.get("client_message_id")):
        return False  # equal words without a delivery identity do not establish a submission
    if any(prior.get(key) and row.get(key) and str(prior[key]) != str(row[key])
           for key in ("msg_id", "client_message_id", "chat_id")):
        return False
    return isinstance(row["cited"], str) and isinstance(prior.get("content"), str) and quote_in(
        row["cited"], word_spans(prior["content"], target))
