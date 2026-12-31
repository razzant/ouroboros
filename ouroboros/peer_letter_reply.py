"""Reply to the words on one part of a local, sender-side peer letter card.

The full key names a part of an immutable progress row, not another history
row or a peer destination. A Web selection never carries a host key or proof.
The capture and every JSON of it hold a part's literal words; each flat text
prints them line-quoted under a one-line header (``source_text``).
"""
from __future__ import annotations

from collections.abc import Mapping

from ouroboros.chat_chain import format_address, parse_address, resolve_row
from ouroboros.delegated_owner_projection import PEER_CAPTURE as CAPTURE
from ouroboros.delegated_owner_projection import PEER_REFERENCE as CORPUS_REFERENCE
from ouroboros.peer_letters import quoted_letter
from ouroboros.store import StoreError

PARTS = {"letter": "original letter", "question": "question", "answered": "answer to question", "answer": "final reply"}
_CONTEXT_FIELDS = ("address", "kind", "row_address", "row_sha256", "letter_part", "letter_id",
                   "question_id", "task_id", "author_label")


class PeerLetterReplyInvalid(ValueError):
    """The submitted Reply cannot be a selection of a local letter part."""


class PeerLetterReplyUnavailable(ValueError):
    """The exact part, its words or its occurrence in the sending room could not be verified."""


def is_key(value) -> bool:
    return isinstance(value, str) and value.lstrip().lower().startswith("letter:")


def is_selection(value) -> bool:
    """Recognize the wire alternative, including malformed objects and disallowed raw keys."""
    return isinstance(value, dict) or is_key(value)


def is_card(row) -> bool:
    return isinstance(row, Mapping) and row.get("is_progress") is True and isinstance(row.get("peer_letter_card"), dict)


def require_part(row, *, web_chat_id):
    if web_chat_id is not None and is_card(row):
        raise PeerLetterReplyInvalid("Choose a letter part rather than the card's status.")


def _physical(address):
    # A saved timestamp is an opaque part of its address, not a date to parse again on this client or Python.
    if not isinstance(address, str) or not address.startswith("row:") or address != address.strip():
        return None
    try:
        row = parse_address(address)
    except ValueError:
        return None
    chat = row["chat_id"]
    return row if -(2**63) <= chat < 2**63 and address.startswith(f"row:{chat}@") else None


def selection(metadata, web_chat_id):
    """Normalize only the sender's selector, before any lookup or client-id replay."""
    value = metadata.get("reply_to")
    part = value.get("letter_part") if isinstance(value, dict) else None
    if (type(web_chat_id) is not int or web_chat_id < 1 or "reply_excerpt" in metadata
            or not isinstance(part, str) or part not in PARTS or set(value) != {"row_address", "letter_part"}
            or not _physical(value["row_address"])):
        raise PeerLetterReplyInvalid("Choose a whole letter part in this chat to reply to it.")
    return dict(value)


def _decode(key):
    if not isinstance(key, str):
        return None
    prefix, _, tail = key.partition(":")
    part, _, physical = tail.partition(":")
    if prefix == "letter" and part in PARTS and (address := _physical(physical)):
        return (part, address) if len(address["row_sha256"]) == 64 else None
    return None


def _context_ref(reference):
    """An owner-corpus target keeps the same reference under its own key, apart from the owner's row."""
    inner = reference.get(CORPUS_REFERENCE) if isinstance(reference, Mapping) else None
    if isinstance(inner, Mapping) and inner.get("address") == reference.get("ref"):
        return {**inner, CAPTURE: reference.get(CAPTURE)}
    return reference


def _bound(reference):
    if (not isinstance(reference, Mapping) or reference.get("kind") != "peer_letter" or reference.get("unresolved")
            or reference.get("excerpt") or not (decoded := _decode(reference.get("address")))):
        return None
    part, address = decoded
    if (reference.get("letter_part"), reference.get("row_address"), reference.get("row_sha256")) != (
            part, format_address(address), address["row_sha256"]):
        return None
    if not all(isinstance(reference.get(key), str) and reference[key] for key in ("task_id", "letter_id")):
        return None
    return decoded


def same_selection(stored, requested):
    decoded = _bound(stored)
    if not decoded or not (address := _physical(requested.get("row_address"))):
        return False
    if "address" in requested:  # the retained reference on Continue names the full key, not just the Web prefix
        return bool(_bound(requested)) and requested["address"] == stored["address"]
    part, accepted = decoded
    return (part == requested.get("letter_part") and accepted["chat_id"] == address["chat_id"]
            and accepted["ts"] == address["ts"] and accepted["row_sha256"].startswith(address["row_sha256"]))


def captured(reference):
    """The host's acceptance capture for this exact key, including a given empty reply."""
    reference = _context_ref(reference)
    fact = reference.get(CAPTURE) if _bound(reference) else None
    if (isinstance(fact, Mapping) and fact.get("key") == reference["address"]
            and isinstance(fact.get("author"), str) and fact["author"] and isinstance(fact.get("words"), str)):
        return fact
    return None


def carry(stored, held):
    """Keep a capture only with its bound reference; the chat row supplies every public field."""
    fact = captured(held)
    return {**stored, CAPTURE: dict(fact)} if _bound(stored) and fact and fact["key"] == stored["address"] else stored


def complete_target(stored, held):
    """Complete a Continue's unread target and its availability together from the same accepted source."""
    if not is_key(stored.get("address")) or captured(stored):
        return stored
    joined = carry(stored, held)
    return {**stored, **target(None, joined)} if joined is not stored else stored


def context_facts(reference):
    ref = _context_ref(reference)
    if not isinstance(ref, Mapping) or not is_key(ref.get("address") or ref.get("ref")):
        return {}
    fact = captured(ref)
    return {CORPUS_REFERENCE: {key: ref[key] for key in _CONTEXT_FIELDS if key in ref},
            **({CAPTURE: dict(fact)} if fact else {})}


def public_target(reference):
    """The locator of a rebuilt quote when its original public preview is no longer held."""
    return {key: reference[key] for key in _CONTEXT_FIELDS if key in reference}


def restored_target(address, body):
    """Rebuild the known source of a corpus row without adding any bytes to the hashed owner row."""
    if is_key(address):
        return target(None, {**body, "ref": address, "address": address})
    return {"address": address, **{key: body[key] for key in ("author", "text", "attachments") if body.get(key)}}


def enrich_target(first, later):
    """An exact missing-body twin may gain the saved proof, not a preview or another part's author."""
    if not captured(first) and (fact := captured(later)) and fact["key"] == first.get("ref"):
        first.update(context_facts(later), author=fact["author"], text=fact["words"], source_available=True)


def _row_part(root, part, address, *, exact=None):
    from ouroboros.place_projection import LetterWordsRefused, letter_words

    row, found = exact if exact is not None else resolve_row(root, address, stream="progress")
    if not is_card(row) or row.get("direction") != "out":
        return None
    fact = row["peer_letter_card"]
    if not all(isinstance(value, str) and value for value in (row.get("task_id"), fact.get("letter_id"), fact.get("to"))):
        return None
    author = fact["to"] if part in {"question", "answer"} else "Ouroboros"
    question_id = None
    if part in {"question", "answered"}:
        side = fact.get(part)
        if (fact.get("state") != "needs_input" or not isinstance(side, dict) or side.get("held")
                or part == "answered" and side.get("delivery_state") not in (None, "confirmed")):
            return None
        question_id, words = side.get("question_id"), side.get("text")
        if not isinstance(question_id, str) or not question_id:
            return None
    else:
        if part == "answer" and (fact.get("state") != "done" or fact.get("reply") != "given" or fact.get("held")):
            return None
        field = "text" if part == "letter" else "answer"
        words = fact.get(field)
        if words is None and field in fact and type(count := fact.get(f"{field}_chars")) is int and count > 0:
            try:
                words = letter_words(root, row["task_id"], fact["letter_id"], part)
            except LetterWordsRefused:
                return None
            if len(words) != count:
                return None
    if not isinstance(words, str) or part != "answer" and not words:
        return None
    return row, found["address"], fact["letter_id"], question_id, author, words


def preview(words: str, cut) -> dict:
    """A part's ``snippet``: its first nonblank line, markup literal, through ``cut``, the Reply preview formatter
    (``chat_references._snippet``, passed in: it imports this module). ``chars`` when the snippet drops words."""
    snippet = cut(next((line for line in words.splitlines() if line.strip()), ""))
    return {"snippet": snippet, **({"chars": len(words)} if snippet != " ".join(words.split()) else {})}


def resolve_selection(root, selected, chat_id, local_reference, cut):
    """Capture only a part of a visible letter whose host could establish a work or ordinary room route."""
    part = selected["letter_part"]
    unavailable = PeerLetterReplyUnavailable("The letter part is unavailable in this chat. Retry or clear the reply.")
    try:
        wanted = _physical(selected["row_address"])
        # Prove the occurrence before asking the letter's retained source for any omitted long words.
        row, found = resolve_row(root, wanted, stream="progress")
        public = local_reference(root, row, chat_id) if is_card(row) else {}
        if not public.get("work_task_id") and not public.get("ordinary"):
            raise unavailable  # a failed lineage read is not a choice to start a new turn here
        if not (resolved := _row_part(root, part, wanted, exact=(row, found))):
            raise unavailable
        row, address, letter_id, question_id, author, words = resolved
        key = f"letter:{part}:{format_address(address).rsplit('#', 1)[0]}#{address['row_sha256']}"
        public.pop("author_default", None)
        public.pop("chars", None)  # the card's status is not the selected part
        public.update(address=key, row_address=format_address(address), letter_part=part, letter_id=letter_id,
                      kind="peer_letter", role="assistant", author_label=author, **preview(words, cut))
        if question_id is not None:
            public["question_id"] = question_id
        return {**public, CAPTURE: {"key": key, "author": author, "words": words}}
    except PeerLetterReplyUnavailable:
        raise
    except (StoreError, OSError, ValueError, TypeError, KeyError) as exc:
        raise unavailable from exc


def target(root, reference):
    """Full source by capture or exact reread. Neither a legacy key nor a preview can speak."""
    reference = _context_ref(reference)
    base = {key: reference[key] for key in _CONTEXT_FIELDS if key in reference}
    if reference.get("ref") and not base.get("address"):
        base["address"] = reference["ref"]
    side = _bound(reference)
    if fact := captured(reference):
        return {**base, CAPTURE: dict(fact), "author": fact["author"], "text": fact["words"], "source_available": True}
    if root is not None and side:
        try:
            read = _row_part(root, *side)
        except (OSError, StoreError, ValueError, TypeError, KeyError):
            read = None
        if read:
            row, _, letter_id, question_id, author, words = read
            if (row["task_id"], letter_id, question_id) == (
                    reference["task_id"], reference["letter_id"], reference.get("question_id")):
                return target(None, {**reference, CAPTURE: {"key": reference["address"], "author": author, "words": words}})
    return {**base, "author": str(base.get("author_label") or "author not recorded"), "text": "", "source_available": False}


def part_identity(view):
    """The full key, author and exact words of a verified letter part whose words stand here: together they make two
    copies one. None for an unavailable source, an empty reply, words already taken out and anything else."""
    if (isinstance(view, Mapping) and view.get("kind") == "peer_letter" and view.get("source_available") is True
            and all(isinstance(view.get(key), str) and view[key] for key in ("address", "author", "text"))):
        return view["address"], view["author"], view["text"]
    return None


def with_letter_once(row):
    """An owner row as the JSON of a Safety check or of Main's authority gives it: a replied letter part under its
    address, part and author, whether its source is available (a given empty reply is) and its words once, as ``text``.
    The acceptance capture holds the same words to bind them to this exact key, so it stays with the stored row; without
    a valid one no words are shown. A row that answers anything else is returned as it is."""
    reply = row.get("reply_to")
    if not isinstance(reply, Mapping) or not is_key(reply.get("address")):
        return row
    view = target(None, {**reply, "ref": reply["address"]})  # a field's body keeps its reference under its own key
    return {**row, "reply_to": {key: value for key, value in view.items() if key != CAPTURE}}


def locator(reference, address=None):
    """Human/model label for the part; the internal key is never a history reader address."""
    address = address or reference.get("address") or reference.get("ref")
    if named := readable_reference(address):
        return f"MultiBrain {PARTS[named['letter_part']]}; {named['row_address']}"
    return "unavailable MultiBrain letter part" if is_key(address) else address


def readable_reference(address):
    if decoded := _decode(address):
        return {"letter_part": decoded[0], "row_address": format_address(decoded[1])}
    return {}


def source_header(reference):
    """The one line that names a part and its author: a line break in a captured label never opens another."""
    decoded = _decode(reference.get("address") or reference.get("ref"))
    side = ("peer" if decoded[0] in {"question", "answer"} else "local") if decoded else "side not recorded"
    fact = captured(reference)
    author = (fact["author"] if fact else _context_ref(reference).get("author_label")) or "author not recorded"
    state = "; source unavailable" if not fact else "; empty reply" if not fact["words"] else ""
    header = f"[Reply source from {author} ({side}; {locator(reference)}); local Reply to Ouroboros{state}]"
    return " ".join(header.splitlines())


def source_words(reference):
    """The captured words, literal; a flat text prints ``quoted_words`` instead."""
    fact = captured(reference)
    return fact["words"] if fact else ""


def quoted_words(reference):
    """The captured words as every flat text prints them: each line quoted (``peer_letters.quoted_letter``), whichever
    side wrote the part, so no line of a peer's reply, and no stamp or transcript pasted into my own letter, reads as
    the host's or my human's. "" both for a given empty reply and an unavailable source: the header tells them apart."""
    words = source_words(reference)
    return quoted_letter(words) if words else ""


def source_text(reference):
    return f"{source_header(reference)}\n{quoted_words(reference)}"


def continuation_source(reference: Mapping, printed: set) -> list[str]:
    """One accepted letter source beside a Continue's input. Only an exact body printed here can be named."""
    if not is_key(reference.get("address")):
        return []
    stamp = source_header(reference)
    fact = captured(reference)
    if not fact or not fact["words"]:
        return [stamp]  # the stamp distinguishes a given empty reply from an unavailable source
    key = fact["key"], fact["author"], fact["words"]
    if key in printed:
        return [stamp, "(Host: full text under this same stamp above.)"]
    printed.add(key)
    return [stamp, quoted_words(reference)]


def quote_context(reference, cited):
    if not cited:
        return "\n" + source_text(reference)
    return f"\n[Local Reply to {locator(reference)}]" + (f"\n{cited}" if isinstance(cited, str) else "")
