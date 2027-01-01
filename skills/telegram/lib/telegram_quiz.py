"""Answering an Ouroboros quiz card from Telegram (#472).

The host's ``chat.quiz`` event carries the card identity (``task_id``,
``quiz_id``). The owner's button tap or reply is relayed to the SAME decision
ingress the web card uses — Host Service ``POST /chat/decision`` →
``task_decision.answer_decision`` — so the answer is idempotent per
``request_id`` (``tg:<bot id>:<update_key>``), first answer wins, and a late answer is
accepted exactly as it is for the browser card. The only state kept here maps a
short callback token and the sent message to that identity: Telegram caps
``callback_data`` at 64 bytes, too short for the ids themselves. A card also
remembers its settled lifecycle state and the host's recorded answer, so the
host's ``chat.quiz_state`` facts edit it forward only. Nothing here parses the
owner's words; a reply is delivered verbatim as their own answer, and a reply's
file (or the fact of why it never arrived), downloaded first, and the part of the
card it quotes ride that same answer.

The card is the answer's receipt. It shows what the host recorded, never what this
bridge sent: the winning option and/or the owner's words, and under them how the
host's delivery stands, in the web card's words (``question_presentation.js``). A
saved, pending or unknown delivery is one status line, a confirmed one none; no line
claims the task read the answer. A tap is also told by a toast. A tap or a text answer gets
a separate message only for a problem: a conflict, a closed question, an error, an
unconfirmed answer or a card that could not be updated (owner's choice, 27 Oct: A).

The card carries the whole authored text: the project it belongs to, the host's
facts about the asking task, the question, the stake, and every option with its
detail. A card longer than one Telegram message is never cut: the explanation
goes out first as ordered plain messages through the client's existing chunker,
and a compact message with the project line, the numbered option labels, the
hint and the keyboard follows last. Only that last message is remembered, so a
tap, a reply to it and the answered-edit keep working exactly as for a short
card; a reply to an earlier explanation part is an ordinary owner message
carrying the bridge's host-row reference. An open question (no
options) is the same card without a keyboard; its hint asks for a reply.

A secret request (the event carries ``secret_request``) is never answered here: the host's
question already says where to enter it, the card has no keyboard and asks for no reply, and a
reply to it is answered locally and posted nowhere, so no value is relayed from this chat.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import weakref
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from .telegram_api import (_LOCALIZED_TEXTS, _TELEGRAM_TEXT_LIMIT, TelegramBindingChanged, _clip_u16, _u16len,
                           row_link_words)
from .telegram_i18n import Index, english
from .telegram_inbound import handed_over
from .telegram_poll_binding import InjectNotAccepted, taken
from .telegram_state import _data_dir, _message_ref, _read_json_file, _state_file

_QUIZ_STATE_FILE = "quiz_state.json"
_MAX_REMEMBERED = 50
_CALLBACK_PREFIX = "qz:"
_BUTTON_LABEL_MAX = 40
_ANSWER_ECHO_MAX = 200
# Minimum room for a single message's answered edit, before accounting for the actual hint and status.
_ANSWERED_EDIT_RESERVE = _ANSWER_ECHO_MAX + 32

HostPost = Callable[[Any, str, Dict[str, Any]], Awaitable[Tuple[int, Dict[str, Any]]]]

_TEXTS_EN = {
    "hint": "Tap an option, or reply to this message with your own answer.",
    "hint_open": "Reply to this message with your answer.",
    "hint_secret": "A reply here is not sent to Ouroboros.",
    "secret_reply": "Not sent: a secret goes only into the protected form in the Ouroboros app. You can delete your message here.",
    "reply_held": "Not sent: this may answer an earlier question. Use that question's buttons or answer it in the Ouroboros app; for a new message, don't reply to the card.",
    "secret_saved": "Saved in Ouroboros.",
    # The host's delivery of an accepted answer, as the web card says it; never a read receipt.
    "status_saved": "Answer saved · the task reads it when it continues",
    "status_pending": "Answer recorded · delivery pending",
    "status_unknown": "Answer recorded · delivery unknown",
    "receipt_delivered": "Answer delivered",
    "receipt_recorded": "Answer recorded",
    "late": "The task had already finished.",
    "lost": "Not accepted: this question was already answered. Recorded answer: {answer}",
    "not_updated": "The question card above could not be updated.",
    "unconfirmed": "The answer was not confirmed (HTTP {status}), so it may not be recorded. "
                   "Send the same answer again later.",
    "already": "This question was already answered.",
    "expired": "This question has expired — the task moved on.",
    "gone": "This question is no longer known to Ouroboros.",
    "failed": "Could not deliver the answer (HTTP {status}). Try again.",
    "answered_line": "Answered: {answer}",
    "answered_plain": "Answered.",
    "answer_file": "📎 {name}",
    "answer_file_too_large": "📎 {name}: not received, too large",
    "answer_file_download_failed": "📎 {name}: not received, the download failed",
    "resumed": "The task continued; an answer is still accepted.",
    "expired_terminal": "The task finished; a late answer is accepted as your message.",
    "superseded": "Replaced by a newer question.",
    "closed": "Question closed.",
    "project": "Project",
    "question": "Question",
    "stake": "At stake",
    "meanwhile": "Continuing meanwhile",
    "waiting": "Waiting for your answer; Stop and the task deadline still apply.",
}
_TEXTS = Index("quiz", _TEXTS_EN, "the question cards sent to the owner's phone: hints, outcomes, lifecycle lines")

# A remembered card's lifecycle only moves forward, as on the web card: a closed
# wait or an expiry never reopens a settled card, and nothing downgrades an answer.
# An answer and a closure are both final, and neither replaces the other: closure is never an answer.
_LIFECYCLE_RANK = {"open": 0, "expired_terminal": 1, "superseded": 2, "answered": 3, "closed": 3}
_FINAL_STATES = ("answered", "closed")
# The host's facts about an answer that a card remembers beside its state.
_ANSWER_FACTS = ("answered_index", "comment", "attachments", "question_delivery")
# What a card keeps of each recorded file (``chat_uploads.answer_files``): its name, size, digest or why not received.
_FILE_FACTS = ("name", "size", "sha256", "unavailable", "limit_bytes")
# Every host fact a settled card's edit shows: a card sent again for its question gets the same edit.
_SETTLED_FACTS = (*_ANSWER_FACTS, "closed_reason")

# The host publishes ``chat.quiz`` and ``chat.quiz_state`` as independent
# coroutines on the extension loop, so a fact could outrun the card's own send
# (nothing remembered yet) or two edits could land out of order. One lock per
# card on the running loop orders creation and every edit, so each edit re-reads
# the stored state before it is sent; a fact that finds no card yet is retained
# and applied right after the card is remembered. Locks live per loop (weakly),
# so a closed loop takes its locks with it.
_CARD_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary())
_RETAINED_FACTS: Dict[str, Dict[str, Any]] = {}


def _texts(lang: Optional[str]) -> Mapping[str, str]:
    return _TEXTS[lang]


def hint(lang: str) -> str:
    return _texts(lang)["hint"]


def hint_open(lang: str) -> str:
    return _texts(lang)["hint_open"]


def hint_secret(lang: str) -> str:
    return _texts(lang)["hint_secret"]


def mint_token(task_id: str, quiz_id: str) -> str:
    """Short stable token for ``callback_data`` (Telegram's 64-byte cap)."""
    return hashlib.sha256(f"{task_id}:{quiz_id}".encode("utf-8")).hexdigest()[:12]


def card_options(raw_options: Any, *, limit: int) -> Tuple[List[str], List[str], Optional[int]]:
    """Labels, details and the recommended index of the event's options."""
    labels: List[str] = []
    details: List[str] = []
    recommended: Optional[int] = None
    for option in raw_options if isinstance(raw_options, list) else []:
        label = str(option.get("label") or "").strip() if isinstance(option, dict) else ""
        if not label or len(labels) >= limit:
            continue
        if option.get("recommended") is True and recommended is None:
            recommended = len(labels)
        labels.append(label)
        details.append(str(option.get("detail") or "").strip())
    return labels, details, recommended


def button_labels(labels: List[str], recommended_index: Optional[int]) -> List[str]:
    """Button captions: the recommended option carries a leading star."""
    return [f"★ {label}" if index == recommended_index else label
            for index, label in enumerate(labels)]


def quiz_keyboard(token: str, labels: List[str]) -> List[List[dict]]:
    """One button row per option; ``callback_data`` = ``qz:<token>:<index>``."""
    return [
        [{"text": f"{index}. {label}"[:_BUTTON_LABEL_MAX],
          "callback_data": f"{_CALLBACK_PREFIX}{token}:{index - 1}"}]
        for index, label in enumerate(labels, 1)
    ]


def _project_line(project_name: str, lang: Optional[str]) -> List[str]:
    name = str(project_name or "").strip()
    return [f"{_texts(lang)['project']}: {name}"] if name else []


def _option_line(index: int, label: str, *, detail: str = "", recommended: bool = False) -> str:
    line = f"{index}. {'★ ' if recommended else ''}{label}"
    return f"{line} — {detail}" if detail else line


def render_quiz_text(question: str, labels: List[str], stake: str, assumption: str,
                     *, wait_for_answer: bool = False, project_name: str = "",
                     option_details: Optional[List[str]] = None,
                     recommended_index: Optional[int] = None,
                     host_facts: str = "", lang: str = "en") -> str:
    """The whole card body, never shortened: every authored field is kept. The card is plain text: its Markdown fields
    (the question and its stake, as the app draws them) show a link to a saved row as its words."""
    texts = _texts(lang)
    details = list(option_details or [])
    lines = _project_line(project_name, lang)
    if host_facts:
        lines.append(host_facts)  # ids, times and counts of one question: a sentence, not a translation key
    lines.append(f"{texts['question']}: {row_link_words(question)}")
    if stake:
        lines.append(f"{texts['stake']}: {row_link_words(stake)}")
    lines.extend(
        _option_line(index, label,
                     detail=str(details[index - 1] or "") if index - 1 < len(details) else "",
                     recommended=recommended_index == index - 1)
        for index, label in enumerate(labels, 1)
    )
    if wait_for_answer:
        lines.append(texts["waiting"])
    elif assumption:
        lines.append(f"{texts['meanwhile']}: {assumption}")
    return "\n".join(lines)


def render_compact_text(labels: List[str], *, project_name: str = "",
                        recommended_index: Optional[int] = None, lang: str = "en") -> str:
    """Repeat the pinned heading only if the keyboard still has room for the original hint and answered edit."""
    options = [_option_line(index, label, recommended=recommended_index == index - 1)
               for index, label in enumerate(labels, 1)]
    compact = "\n".join(_project_line(project_name, lang) + options)
    if project_name and _u16len(f"{compact}\n{_TEXTS_EN['hint']}") + _ANSWERED_EDIT_RESERVE > _TELEGRAM_TEXT_LIMIT:
        return "\n".join(_project_line(project_name, None) + options)
    return compact


def answered_edit_reserve(lang: str, hint_text: Optional[str] = None) -> int:
    """Translations keep 1.6.31's empty-answer comparison so a retry reproduces the confirmed card.
    For English pins, count every copy of the preview and the space freed by replacing the actual hint."""
    preview = "." * (_ANSWER_ECHO_MAX + 1) if english(lang) else ""

    def chrome(texts: Mapping[str, str]) -> int:
        line = texts.format("answered_line", answer=preview)
        statuses = (texts[key] for key in ("status_saved", "status_pending", "status_unknown"))
        return _u16len(f"\n{line}\n") + max(map(_u16len, statuses))

    written = chrome(_texts(None))
    reserve = _ANSWERED_EDIT_RESERVE
    if preview:
        freed = _u16len("\n" + (hint(lang) if hint_text is None else hint_text))
        reserve = max(reserve, written - freed)
    return reserve + max(0, chrome(_texts(lang)) - written)


async def send_quiz_card(client, chat_id: int, *, body: str, compact: str, hint_text: str,
                         keyboard: List[List[dict]], reserve: int = _ANSWERED_EDIT_RESERVE) -> Tuple[int, bool]:
    """Send the card; return the keyboard message id and whether it overflowed.

    A card that fits Telegram's per-message limit (UTF-16 units) WITH room for
    its later answered edit (``answered_edit_reserve``) is one message with the
    keyboard. A longer one is sent as ordered plain parts through the client's
    chunker, then the compact keyboard message; nothing authored is truncated,
    only a hint too long for that message is.
    """
    async def send(text: str) -> int:
        # An open question (no options) carries no keyboard: a plain message
        # the owner replies to, remembered exactly like a keyboard message.
        if keyboard:
            return int(await client.send_message_with_inline_keyboard(
                chat_id, text, keyboard, parse_mode="") or 0)
        return int(await client.send_message(chat_id, text, parse_mode="") or 0)

    full = f"{body}\n{hint_text}"
    if _u16len(full) + reserve <= _TELEGRAM_TEXT_LIMIT:
        return await send(full), False
    await client.send_message(chat_id, body, parse_mode="")
    room = getattr(client, "text_limit", _TELEGRAM_TEXT_LIMIT) - _u16len(f"{compact}\n")
    return await send(f"{compact}\n{_clip_u16(hint_text, room)}"), True


def _load(api) -> Dict[str, Any]:
    data = _read_json_file(_state_file(api, _QUIZ_STATE_FILE))
    data = data if isinstance(data, dict) else {}
    quizzes, bots = data.get("quizzes"), data.get("bots")
    return {"quizzes": dict(quizzes) if isinstance(quizzes, dict) else {},
            "bots": dict(bots) if isinstance(bots, dict) else {}}


def _bot_cards(data: Dict[str, Any], bot: str) -> Tuple[Dict[str, Any], str]:
    """Where one bot's cards live, and the prefix of its keys there: a card's message id means
    something only to the bot that sent it, and one question can have a card at each. Every
    named bot's cards share ``bots``, keyed ``<bot id>:<token>``, in one order, as before this file
    named its bots: a card stays while it is among the newest ``_MAX_REMEMBERED``, however many
    bots sent cards after it. ``""`` (a token naming no bot) is ``quizzes``, keyed by token, where
    cards saved before this file named its bots also stay: their sender is unknown."""
    return (data["bots"], f"{bot}:") if bot else (data["quizzes"], "")


def _forward_only(held: Any, record: Dict[str, Any]) -> Dict[str, Any]:
    """``record`` as stored over ``held``, the card's remembered record: nothing stored rolls a
    settled state back, so a card sent again for its question (the outbox repeating its handler
    after an edit that had to wait, or the question published again) keeps it and its facts."""
    if not isinstance(held, dict):
        return dict(record)
    record = dict(record)
    if held.get("message_id") == record.get("message_id") and held.get("creation_edits"):
        record.setdefault("creation_edits", held["creation_edits"])
    was, state = str(held.get("state") or "open"), str(record.get("state") or "open")
    rank, held_rank = _LIFECYCLE_RANK.get(state, 0), _LIFECYCLE_RANK.get(was, 0)
    if rank > held_rank or (rank == held_rank and (was not in _FINAL_STATES or state == was)):
        return dict(record)
    kept = {key: value for key, value in record.items() if key != "state" and key not in _SETTLED_FACTS}
    return {**kept, "state": was, **{key: held[key] for key in _SETTLED_FACTS if key in held}}


def remember_quiz(api, bot: str, token: str, record: Dict[str, Any]) -> None:
    """Bounded token → card mapping: the newest ``_MAX_REMEMBERED`` cards (``_bot_cards``),
    whose lifecycle only moves forward (``_forward_only``)."""
    data = _load(api)
    quizzes, prefix = _bot_cards(data, bot)
    key = f"{prefix}{token}"
    quizzes[key] = _forward_only(quizzes.pop(key, None), record)
    for stale in list(quizzes)[:-_MAX_REMEMBERED]:
        quizzes.pop(stale, None)
    path = _state_file(api, _QUIZ_STATE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def quiz_for_token(api, bot: str, token: str) -> Optional[Dict[str, Any]]:
    quizzes, prefix = _bot_cards(_load(api), bot)
    record = quizzes.get(f"{prefix}{token or ''}")
    return dict(record) if isinstance(record, dict) else None


def _tapped_card(api, bot: str, token: str) -> Optional[Dict[str, Any]]:
    """What a tap answers: its button names the question by token, whichever bot sent the card,
    so a card saved before this file named its bots still answers it, but with no message id to
    edit: a tap on an old card must not lose the answer, and its sender stays unknown."""
    record = quiz_for_token(api, bot, token)
    legacy = quiz_for_token(api, "", token) if record is None and bot else None
    return {**legacy, "message_id": 0} if legacy else record


def remember_state(api, bot: str, token: str, record: Dict[str, Any], state: str,
                   facts: Optional[Dict[str, Any]] = None) -> None:
    """Persist a settled lifecycle state on the card: the no-rollback evidence. An answer
    also keeps the host's recorded facts (``merge_answer_facts``) for later partial facts,
    and a closure its stated reason; given ``facts`` replace the earlier ones (``_SETTLED_FACTS``)."""
    if not _LIFECYCLE_RANK.get(state, 0):
        return
    updated = {key: value for key, value in record.items() if facts is None or key not in _SETTLED_FACTS}
    updated.update(state=state, **(facts or {}))
    if updated != record:
        remember_quiz(api, bot, token, updated)


def quiz_for_message(api, bot: str, chat_id: int, message_id: int) -> Optional[Dict[str, Any]]:
    """The card ``bot`` sent as ``message_id`` in ``chat_id`` (for reply-to answers).

    A card saved before this file named its bots is no anchor: a matching number does not say
    which bot's message this is. So a reply at its number, unless ``bot``'s own map knows the
    message as something else, comes back marked ``ambiguous``: it answers and edits nothing, and
    the caller keeps the reply here with a route to the question rather than post it as input on
    a guess (a secret request's reply whatever it holds, another one unless it is a command).
    """
    if not message_id:
        return None

    def sent_as_this(record: Any) -> bool:
        return (isinstance(record, dict) and int(record.get("chat_id") or 0) == int(chat_id)
                and int(record.get("message_id") or 0) == int(message_id))

    data = _load(api)
    quizzes, prefix = _bot_cards(data, bot)
    for key, record in quizzes.items():
        if key.startswith(prefix) and sent_as_this(record):
            return dict(record)
    if bot and not _message_ref(api, bot, chat_id, message_id):
        for record in data["quizzes"].values():
            if sent_as_this(record):
                return {**record, "message_id": 0, "ambiguous": True}
    return None


def _decision_ref(record: Mapping[str, Any], request_key: str, bot: str) -> Dict[str, str]:
    """This very tap or reply's request and its question. The host answers a repeated request id with its recorded
    answer, before reading this one. So it names this very tap or reply (``update_key``, the same on every server);
    an update id is one server's queue number, and nothing here is unique across bots without the bot."""
    return {"request_id": f"tg:{f'{bot}:' if bot else ''}{request_key}",
            "decision_id": f"quiz:{record.get('task_id')}:{record.get('quiz_id')}"}


async def _deliver(
    api, post: HostPost, record: Dict[str, Any], *,
    option_index: Optional[int], comment: str, request_key: str, bot: str, attachments: Optional[list] = None,
    excerpt: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    body: Dict[str, Any] = _decision_ref(record, request_key, bot)
    if bot and record.get("chat_id"):  # where the owner answered: a late answer's turn replies there (the host's check)
        body["surface"] = {"kind": "telegram", "conversation_id": str(record["chat_id"]), "bot_id": bot}
    if option_index is not None:
        body["option_index"] = int(option_index)
    if comment:
        body["comment"] = comment
    if attachments:  # the Reply's one file, parked here, or the fact of why it never arrived
        body["attachments"] = list(attachments)
    body.update(excerpt or {})  # the part of the card he selected (``telegram_inbound.selected_excerpt``)
    return taken(await post(api, "/chat/decision", body))


def _winner(fact: Mapping[str, Any]) -> Dict[str, Any]:
    """The recorded answer a host fact names: its option index, the owner's own words and/or its Reply's files."""
    index, comment, files = fact.get("answered_index"), fact.get("comment"), fact.get("attachments")
    files = [{key: item[key] for key in _FILE_FACTS if key in item}
             for item in (files if isinstance(files, list) else []) if isinstance(item, dict)]
    return {**({"answered_index": index} if isinstance(index, int) and not isinstance(index, bool) else {}),
            **({"comment": comment} if isinstance(comment, str) and comment else {}),
            **({"attachments": files} if files else {})}


def _accepted_answer_receipt(status: int, payload: Mapping[str, Any]) -> bool:
    """Only an HTTP 2xx naming ``ok=True`` and ``state="answered"`` confirms an accepted answer."""
    return 200 <= status < 300 and payload.get("ok") is True and str(payload.get("state") or "") == "answered"


# An older host's own per-skill throttle, answered before it read the request: a fact of that one read, never a verdict
# about the owner's answer. Today's says ``not_accepted`` beside it, and the update is asked again (``taken``).
_RATE_LIMIT_STATUS = 429


async def _rejoin(api, post: HostPost, record: Dict[str, Any], request_key: str, bot: str) -> Tuple[str, Dict[str, Any]]:
    """The host's read of whether THIS request is the question's recorded answer (``/chat/decision`` ``rejoin``:
    nothing is sent or delivered again): ``recorded`` with its valid 2xx receipt; ``absent`` only on the
    authoritative 404 ``request_not_recorded`` (carrying ``state`` when known so another request's answer or
    closure avoids a download, while ``expired_terminal`` still takes the late-answer path); ``unreadable`` on
    5xx, a bare ``429`` or malformed/non-JSON 2xx; ``refused`` on other 4xx (``status`` in payload). The one proof a
    file answer is this Reply's own; equal words or bytes from another request never are. A failed request raises."""
    status, payload = taken(await post(api, "/chat/decision", {**_decision_ref(record, request_key, bot), "rejoin": True}))
    if _accepted_answer_receipt(status, payload):
        return "recorded", payload
    if status == 404 and payload.get("reason_code") == "request_not_recorded":
        return "absent", payload
    if status < 400 or status >= 500 or status == _RATE_LIMIT_STATUS:
        return "unreadable", {**payload, "status": status}
    return "refused", {**payload, "status": status}


async def _read_back(api, post: HostPost, record: Dict[str, Any], request_key: str, bot: str) -> Tuple[str, Dict[str, Any]]:
    """After an unknown outcome of a file answer, the one exact read: ``("recorded", receipt)`` when this request
    is the recorded answer, ``("absent", payload)`` when the host says not recorded (carrying ``state`` if final), or
    ``("unknown", {})`` when this read could not settle it. A binding change or cancellation passes through."""
    try:
        return await _rejoin(api, post, record, request_key, bot)
    except TelegramBindingChanged:
        raise
    except Exception:
        return "unknown", {}


def _final_absent_outcome(
    payload: Mapping[str, Any], prior: Optional[Mapping[str, Any]] = None,
) -> Optional[Tuple[int, Dict[str, Any], str]]:
    """When authoritative 404 ``request_not_recorded`` names a final state (another request answered, or explicitly
    closed — never ``expired_terminal``), return the terminal outcome without downloading or submitting again."""
    state = str(payload.get("state") or "")
    if state == "answered":
        facts = dict(payload)
        if isinstance(prior, Mapping) and str(prior.get("state") or "") == "answered" and not _winner(facts):
            facts = {**facts, **merge_answer_facts(prior, facts)}
        return 409, facts, "conflict"
    if state == "closed":
        return 409, dict(payload), "closed"
    return None


def _resolve_read_back(
    read_kind: str, receipt: Mapping[str, Any], prior: Optional[Mapping[str, Any]] = None,
) -> Optional[Tuple[int, Dict[str, Any], str]]:
    """Turn a conclusive read-back (``recorded`` or final ``absent``) into its terminal outcome."""
    if read_kind == "recorded":
        return 200, dict(receipt), "accepted"
    if read_kind == "absent":
        return _final_absent_outcome(receipt, prior)
    return None


async def _answer_with_file(api, post: HostPost, record: Dict[str, Any], answer_text: str, receive, *,
                            request_key: str, bot: str, excerpt: Optional[Mapping[str, Any]]) -> Tuple[int, Dict[str, Any], str]:
    """``(status, payload, outcome)`` of a Reply that carries a file: received only once the host said this request
    has no answer (``request_not_recorded``) and the question is not already answered or closed (``expired_terminal``
    still takes the late-answer path), sent with the caption as ONE answer, then read back once by request after a
    raised send, a 5xx, or an invalid 2xx. An unconfirmed initial read never sends, downloads, asks to resend, or
    strands later updates; the send is never repeated; equal content proves nothing."""
    try:
        kind, payload = await _rejoin(api, post, record, request_key, bot)
    except (TelegramBindingChanged, InjectNotAccepted):
        raise
    except Exception as exc:
        api.log("warning", f"Telegram quiz rejoin failed ({type(exc).__name__}).")
        return 0, {}, "unreachable"
    if kind == "recorded":
        return 200, payload, "accepted"
    if kind == "unreadable":
        return 0, {}, "unreachable"
    if kind == "refused":
        status = int(payload.get("status") or 400)
        return status, payload, _outcome(status, payload, None)
    if final := _final_absent_outcome(payload):
        return final
    fields, parked = await receive()
    with handed_over(parked):  # the host's copy, if it recorded one, is its own
        try:
            status, payload = await _deliver(api, post, record, option_index=None, comment=answer_text,
                                             request_key=request_key, bot=bot, attachments=fields.get("attachments"), excerpt=excerpt)
        except (TelegramBindingChanged, InjectNotAccepted):
            raise
        except Exception:
            read_kind, receipt = await _read_back(api, post, record, request_key, bot)
            if resolved := _resolve_read_back(read_kind, receipt):
                return resolved
            raise
    if _accepted_answer_receipt(status, payload):
        return status, payload, "accepted"
    if 400 <= status < 500:
        return status, payload, _outcome(status, payload, None)
    read_kind, receipt = await _read_back(api, post, record, request_key, bot)
    if resolved := _resolve_read_back(read_kind, receipt, payload if status >= 500 else None):
        return resolved
    return 0, {}, "unreachable"


def _delivery(fact: Mapping[str, Any]) -> Dict[str, Any]:
    """The host's projected answer delivery (``owner_quiz.question_delivery_projection``)."""
    view = fact.get("question_delivery")
    if not isinstance(view, dict) or view.get("kind") != "answer" or view.get("state") not in ("owed", "delivered"):
        return {}
    return {key: view[key] for key in ("kind", "state", "reason_code", "dismissed") if key in view}


def merge_answer_facts(held: Mapping[str, Any], fact: Mapping[str, Any]) -> Dict[str, Any]:
    """One answered fact over what is already known of the card: its winner and delivery.

    Host facts arrive in any order and some name only a part: a read acknowledgement carries
    the delivery alone, and absence never clears a winner. A fact naming any winner field
    names the whole winner (first answer wins, so it never changes) and is never mixed with
    another fact's fields or with this bridge's own attempt. Delivery moves forward only: an
    older ``owed`` snapshot never takes back a ``delivered`` one.
    """
    facts = _winner(fact) or _winner(held)
    old, new = _delivery(held), _delivery(fact)
    delivery = old if not new or (old.get("state") == "delivered" and new.get("state") != "delivered") else new
    return {**facts, **({"question_delivery": delivery} if delivery else {})}


def _status_line(facts: Mapping[str, Any], lang: str) -> str:
    """The card's delivery line: saved, pending or unknown while owed (dismissed included:
    removal from current questions delivers nothing), none once delivered or unknown to the host."""
    delivery = _delivery(facts)
    if delivery.get("state") != "owed":
        return ""
    reason = delivery.get("reason_code")
    key = ("status_saved" if reason == "awaiting_recipient_read"
           else "status_unknown" if reason == "late_answer_delivery_unknown" else "status_pending")
    return _texts(lang)[key]


def _receipt(facts: Mapping[str, Any], late: bool, lang: str) -> str:
    """One sentence on an accepted answer from the host's facts alone: the owed status, a
    confirmed delivery, or only the record. ``forwarded`` proves neither a reader nor a place."""
    texts = _texts(lang)
    state = _delivery(facts).get("state")
    line = _status_line(facts, lang) or texts["receipt_delivered" if state == "delivered" else "receipt_recorded"]
    return f"{line}." + (f" {texts['late']}" if late else "")


def _echo(answer: str) -> str:
    return _clip_u16(answer, _ANSWER_ECHO_MAX, content=True)


def _format_attachment(item: Mapping[str, Any], texts: Mapping[str, str], *, max_u16: Optional[int] = None) -> str:
    key = {"too_large": "answer_file_too_large", "download_failed": "answer_file_download_failed"}.get(
        str(item.get("unavailable") or ""), "answer_file")
    raw_name = str(item.get("name") or "attachment")
    rendered = texts.format(key, name=_echo(raw_name))
    if max_u16 is not None and _u16len(rendered) > max_u16:
        # Keep the file glyph and refusal reason intact by clipping the file name first.
        chrome = _u16len(texts.format(key, name=""))
        name_budget = max_u16 - chrome
        if name_budget >= 2:
            return texts.format(key, name=_clip_u16(raw_name, name_budget))
        return _clip_u16(rendered, max(1, max_u16))
    return rendered


def _answer_echo(record: Mapping[str, Any], facts: Mapping[str, Any], lang: Optional[str], *, room: Optional[int] = None) -> str:
    """The recorded answer: the option and/or owner's words, with each host file/limit fact on its
    own line (``📎 ...`` — never a link) so host facts stay visually distinct from any caption.
    When ``room`` (UTF-16 units) is tight, the caption gives way before the file/result fact."""
    options = list(record.get("options") or [])
    index = facts.get("answered_index")
    option_part = (f"{index + 1}. {options[index]}" if 0 <= index < len(options) else f"{index + 1}.") if index is not None else ""
    comment = str(facts.get("comment") or "")
    words = " — ".join(part for part in (option_part, _echo(comment) if comment else "") if part)
    texts = _texts(lang)
    items = [item for item in (facts.get("attachments") or ()) if isinstance(item, Mapping)]
    file_parts = [_format_attachment(item, texts) for item in items]
    files_block = "\n".join(file_parts)
    joined = "\n".join(part for part in (words, files_block) if part)
    if room is None or _u16len(joined) <= room:
        return joined
    fixed = "\n".join(part for part in (option_part, files_block) if part)
    if items and _u16len(fixed) > room:
        opt_cost = _u16len(option_part) + _u16len("\n") if option_part else 0
        avail = max(1, room - opt_cost - max(0, len(items) - 1))
        per_item = max(1, avail // len(items))
        file_parts = [_format_attachment(item, texts, max_u16=per_item) for item in items]
        files_block = "\n".join(file_parts)
        fixed = "\n".join(part for part in (option_part, files_block) if part)
    if comment:
        comment_sep = _u16len(" — ") if option_part else (_u16len("\n") if files_block else 0)
        comment_budget = room - _u16len(fixed) - comment_sep
        if comment_budget >= 2 or (not fixed and comment_budget >= 1):
            clipped_comment = _clip_u16(_echo(comment), comment_budget)
            words = " — ".join(part for part in (option_part, clipped_comment) if part)
            assembled = "\n".join(part for part in (words, files_block) if part)
            return _clip_u16(assembled, max(1, room))
    return _clip_u16(fixed or joined, max(1, room))


def _answered_text(record: Mapping[str, Any], facts: Mapping[str, Any], lang: Optional[str]) -> str:
    """The settled card: its text, the recorded answer and the delivery line. Short of room, the caption gives way
    first and a file's fact last (``_answer_echo``). An English wording longer than the original gives way before
    either, as the original says the same; another language keeps its own label and status."""
    def card(lang: Optional[str], answer: str) -> str:
        texts, status = _texts(lang), _status_line(facts, lang)
        line = texts.format("answered_line", answer=answer) if answer else texts["answered_plain"]
        return f"{record.get('text') or ''}\n{line}" + (f"\n{status}" if status else "")

    text = card(lang, _answer_echo(record, facts, lang))
    if _u16len(text) > _TELEGRAM_TEXT_LIMIT and english(lang):
        original = card(None, _answer_echo(record, facts, None))
        text, lang = (original, None) if _u16len(original) < _u16len(text) else (text, lang)
    if _u16len(text) <= _TELEGRAM_TEXT_LIMIT:
        return text
    one, two = _u16len(card(lang, ".")), _u16len(card(lang, ".."))  # a wording may repeat the answer
    return card(lang, _answer_echo(record, facts, lang, room=max(1, (_TELEGRAM_TEXT_LIMIT - one) // (two - one) + 1)))


def lifecycle_edit(
    record: Dict[str, Any], event: Dict[str, Any], lang: str,
) -> Optional[Tuple[str, List[List[dict]]]]:
    """``_edit`` in words that fit: when this language's (a wording pinned after the card went out) make it
    longer than one message, Telegram would refuse it, so the English as written says it."""
    edit = _edit(record, event, lang)
    return _edit(record, event, None) if edit and _u16len(edit[0]) > _TELEGRAM_TEXT_LIMIT else edit


def _edit(record: Dict[str, Any], event: Dict[str, Any], lang: Optional[str]) -> Optional[Tuple[str, List[List[dict]]]]:
    """The (text, keyboard) edit a host ``chat.quiz_state`` fact asks of a sent card.

    ``None`` when the fact changes nothing here: a state this card cannot show, an
    ``open`` that does not close a wait, a fact older than the card's own state, or
    the other final state.
    The card mirrors the web one (``web/modules/question_presentation.js``): an
    answer settles it on the recorded option and/or the owner's own words and the
    host's delivery line, keeping what an earlier fact recorded (``merge_answer_facts``);
    a closed wait drops the waiting line; an expired card stays answerable, because a late
    answer is still accepted as the owner's message (В17a=A); a superseded card is
    a read-only record, and so is a closed question, which states its closure and the
    stated reason, never an answer. A final state is always re-applied — the edit is idempotent.
    """
    state = str(event.get("state") or "")
    held = str(record.get("state") or "open")
    if state not in _LIFECYCLE_RANK or (state == "open" and event.get("wait_for_answer") is not False):
        return None
    if _LIFECYCLE_RANK[state] < _LIFECYCLE_RANK.get(held, 0) or (held in _FINAL_STATES and state != held):
        return None
    texts = _texts(lang)
    base = str(record.get("text") or "")
    if state == "closed":
        reason = str(event.get("closed_reason") or record.get("closed_reason") or "").strip()
        return f"{base}\n{texts['closed']}" + (f"\n{_echo(reason)}" if reason else ""), []
    if state == "answered" and not record.get("secret"):
        return _answered_text(record, merge_answer_facts(record, event), lang), []
    if state == "superseded":
        return f"{base}\n{texts['superseded']}", []
    if record.get("secret"):  # its form is in the app: no late-answer line, no buttons, no reply prompt
        return (f"{base}\n{texts['secret_saved']}" if state == "answered" else f"{base}\n{texts['hint_secret']}"), []
    status = texts["resumed" if state == "open" else "expired_terminal"]
    labels = [str(label) for label in record.get("options") or []]
    if not labels:
        return f"{base}\n{status}\n{texts['hint_open']}", []
    token = mint_token(str(record.get("task_id") or ""), str(record.get("quiz_id") or ""))
    return f"{base}\n{status}\n{texts['hint']}", quiz_keyboard(token, labels)


def lifecycle_target(
    api, bot: str, event: Dict[str, Any], lang: str,
) -> Optional[Tuple[int, int, str, List[List[dict]]]]:
    """``(chat_id, message_id, text, keyboard)`` for a card ``bot`` sent here, else ``None``.

    A card never sent to Telegram has nothing to edit. A settled state is
    remembered before the edit: it is the host's fact, whatever the edit does.
    """
    task_id = str(event.get("task_id") or "").strip()
    quiz_id = str(event.get("quiz_id") or "").strip()
    token = mint_token(task_id, quiz_id)
    record = quiz_for_token(api, bot, token) if task_id and quiz_id else None
    message_id = int((record or {}).get("message_id") or 0)
    edit = lifecycle_edit(record, event, lang) if record and message_id else None
    if record is None or edit is None:
        return None
    state, facts = str(event.get("state") or ""), None
    if state == "answered":
        facts = merge_answer_facts(record, event)
    elif state == "closed":  # its stated reason too: a card sent again is closed in the same words
        reason = str(event.get("closed_reason") or record.get("closed_reason") or "").strip()
        facts = {"closed_reason": reason} if reason else {}
    remember_state(api, bot, token, record, state, facts)
    return int(record.get("chat_id") or 0), message_id, edit[0], edit[1]


def card_lock(token: str) -> asyncio.Lock:
    """The running loop's lock for one card (bounded like the remembered cards)."""
    locks = _CARD_LOCKS.setdefault(asyncio.get_running_loop(), {})
    lock = locks.get(token)
    if lock is None:
        idle = [key for key, held in locks.items() if not held.locked()]
        for stale in idle[:max(0, len(locks) - _MAX_REMEMBERED)]:
            locks.pop(stale, None)
        lock = locks[token] = asyncio.Lock()
    return lock


def _retain_fact(token: str, event: Dict[str, Any]) -> None:
    """Keep the highest-ranked fact that arrived before its card was remembered; two answered
    facts merge, so a later delivery-only fact never drops the winner the first one named."""
    held = _RETAINED_FACTS.get(token) or {}
    if _LIFECYCLE_RANK.get(str(event.get("state") or ""), 0) >= _LIFECYCLE_RANK.get(str(held.get("state") or ""), 0):
        fact = dict(event)
        if fact.get("state") == "answered" and held.get("state") == "answered":
            fact = {key: value for key, value in fact.items() if key not in _ANSWER_FACTS}
            fact.update(merge_answer_facts(held, event))
        _RETAINED_FACTS.pop(token, None)
        _RETAINED_FACTS[token] = fact
    for stale in list(_RETAINED_FACTS)[:-_MAX_REMEMBERED]:
        _RETAINED_FACTS.pop(stale, None)


def _any_card(api, token: str) -> bool:
    data = _load(api)
    return token in data["quizzes"] or any(key.endswith(f":{token}") for key in data["bots"])


def card_follows(api, event: Dict[str, Any]) -> bool:
    """Whether a ``chat.quiz_state`` fact has a remembered card to follow (its outbox filter). A fact for a card
    not remembered yet is kept for that card's creation (``apply_retained_fact``, which reads the host's record
    too), so it never waits in the outbox, for a bot token or for a day."""
    task_id, quiz_id = str(event.get("task_id") or "").strip(), str(event.get("quiz_id") or "").strip()
    token = mint_token(task_id, quiz_id) if task_id and quiz_id else ""
    if not token or _any_card(api, token):
        return bool(token)
    _retain_fact(token, event)
    return False


async def _apply_fact(api, token: str, event: Dict[str, Any], lang: str, client_factory, *, creation=False) -> None:
    # Only this client's own card can be edited; another bot's waits for its bot. No card at all needs no client
    # (nor a bot token): its creation applies the fact, and reads the host's record too.
    client = client_factory() if _any_card(api, token) else None
    if client is None or quiz_for_token(api, client.bot_id, token) is None:
        _retain_fact(token, event)  # the card's send may still be in flight
        return
    target = lifecycle_target(api, client.bot_id, event, lang)
    if target is None:
        return
    if creation:
        record = quiz_for_token(api, client.bot_id, token)
        edits = record.get("creation_edits") or []
        if edits and edits[-1] == list(target):
            return  # the journal already replayed this exact presentation
        remember_quiz(api, client.bot_id, token, {**record, "creation_edits": [*edits, list(target)]})
    if not await client.edit_message_text_with_inline_keyboard(*target, parse_mode=""):
        api.log("warning", f"Telegram quiz card edit failed ({event.get('state')}).")  # never retried


async def follow_lifecycle(api, event: Dict[str, Any], lang: str, *, client_factory) -> None:
    """Apply one ``chat.quiz_state`` fact under its card's lock (see ``_CARD_LOCKS``)."""
    task_id = str(event.get("task_id") or "").strip()
    quiz_id = str(event.get("quiz_id") or "").strip()
    if not task_id or not quiz_id:
        return
    token = mint_token(task_id, quiz_id)
    async with card_lock(token):
        await _apply_fact(api, token, event, lang, client_factory)


def _settled_fact(record: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The settled state a remembered card holds, as the host fact that settled it (``_SETTLED_FACTS``)."""
    state = str((record or {}).get("state") or "")
    if not _LIFECYCLE_RANK.get(state, 0):
        return None
    return {"task_id": record.get("task_id"), "quiz_id": record.get("quiz_id"), "state": state,
            **{key: record[key] for key in _SETTLED_FACTS if key in record}}


def _host_fact(data_dir: Any, published: Mapping[str, Any]) -> Dict[str, Any]:
    """The host's own record of the question (``owner_quiz``, written before any fact about it is published) as the
    fact a card created now applies: an answer with its winner and delivery, a closure with its reason, a finished
    task's expiry, or a wait that ended after the card was published waiting. ``{}`` when it is open or unreadable
    (unknown, never taken for open)."""
    from ouroboros.owner_quiz import question_delivery_projection, quiz_states

    task_id, quiz_id = str(published.get("task_id") or ""), str(published.get("quiz_id") or "")
    block = quiz_states(data_dir, task_id).get(quiz_id) if task_id and quiz_id else None
    state = str((block or {}).get("state") or "")
    fact: Dict[str, Any] = {"task_id": task_id, "quiz_id": quiz_id, "state": state}
    if state == "answered":
        fact.update(_winner(block))
        if delivery := question_delivery_projection(block):
            fact["question_delivery"] = delivery
    elif state == "closed" and str(block.get("closed_reason") or "").strip():
        fact["closed_reason"] = str(block["closed_reason"])
    elif state == "open" and block.get("wait_ended_at") and published.get("wait_for_answer") is True:
        fact["wait_for_answer"] = False
    elif state not in _LIFECYCLE_RANK or state == "open":
        return {}
    return fact


async def apply_retained_fact(api, token: str, lang: str, *, client_factory, published=None) -> None:
    """After creation, replay its exact edits before reading newer facts. The bounded card record keeps those
    presentations for this message id, not another owner-quiz truth. The outbox replays confirmed/unknown parts
    without sending, and retries only known-unsent ones, even after a reload or another host answer. A newer
    fact appends an edit, never changes a pending part's fingerprint. A newly sent card starts its own sequence.
    Host state remains authoritative; unreadable leaves the facts known here."""
    client = client_factory()
    record = quiz_for_token(api, client.bot_id, token)
    for target in (record or {}).get("creation_edits") or []:
        await client.edit_message_text_with_inline_keyboard(*target, parse_mode="")
    outran = _RETAINED_FACTS.pop(token, None)
    held = _settled_fact(record)
    asked = published if published and str(published.get("state") or "open") != "open" else None
    host = await asyncio.to_thread(_host_fact, _data_dir(api), published) if published else {}
    for fact in (held, asked, outran, host):
        if fact:
            _retain_fact(token, fact)
    event = _RETAINED_FACTS.pop(token, None)
    if event is not None:
        await _apply_fact(api, token, event, lang, client_factory, creation=True)


def _outcome(status: int, payload: Mapping[str, Any], attempted: Optional[Mapping[str, Any]]) -> str:
    """``accepted``, ``conflict``, ``closed``, ``unconfirmed`` or ``refused``: the host's state and
    recorded winner outrank the HTTP code. A 409 or a 5xx naming the recorded winner is accepted
    when that winner is this very answer (sent again after an unconfirmed one, or recorded with its
    delivery still owed) and a conflict otherwise: before refusing a later answer the host retries
    the owed delivery of the earlier winner, and that retry can fail with a 503 carrying the earlier
    winner. A 5xx naming no winner leaves the outcome unknown. ``attempted=None`` (a Reply's file):
    no equal content makes a winner this answer; only the host's record of this request does (``_rejoin``).
    The same words about another part of the card are another answer (``reply_excerpt``)."""
    state, winner = str(payload.get("state") or ""), _winner(payload)
    if status < 400:
        return "accepted"
    if status == 409 and state == "closed":
        return "closed"
    if (status == 409 and (state == "answered" or winner)) or (status >= 500 and state == "answered" and winner):
        about = {"reply_excerpt": payload["reply_excerpt"]} if payload.get("reply_excerpt") else {}
        return "accepted" if attempted is not None and {**winner, **about} == dict(attempted) else "conflict"
    return "unconfirmed" if status >= 500 else "refused"


def _refusal_text(status: int, lang: str) -> str:
    """No answer recorded, or (any 5xx) none confirmed: its outcome stays unknown."""
    texts = _texts(lang)
    if status >= 500:
        return texts.format("unconfirmed", status=status)
    return texts["gone"] if status == 404 else texts["expired"] if status == 409 else texts.format("failed", status=status)


def _lost(record: Mapping[str, Any], facts: Mapping[str, Any], lang: str) -> str:
    answer = _answer_echo(record, facts, lang)
    return _texts(lang).format("lost", answer=answer) if answer else _texts(lang)["already"]


async def _settle_answer(api, client, record: Dict[str, Any], payload: Dict[str, Any],
                         lang: str) -> Tuple[bool, Dict[str, Any]]:
    """Settle the card on the host's record; ``(edit landed, merged facts)``. A failed edit
    is returned to the caller to say once, never retried."""
    token = mint_token(str(record.get("task_id") or ""), str(record.get("quiz_id") or ""))
    fact = {**payload, "state": "answered"}
    # The card's lifecycle lock (``_CARD_LOCKS``): an expiry edit already on the wire
    # lands first, then this answer re-reads the stored card and settles it last.
    async with card_lock(token):
        record = quiz_for_token(api, client.bot_id, token) or record
        facts = merge_answer_facts(record, fact)
        edit = lifecycle_edit(record, fact, lang)
        message_id = int(record.get("message_id") or 0)
        if edit is None:
            return True, facts
        remember_state(api, client.bot_id, token, record, "answered", facts)
        if not message_id:
            return True, facts
        settled = await client.edit_message_text_with_inline_keyboard(
            int(record.get("chat_id") or 0), message_id, edit[0], edit[1], parse_mode="")
    if not settled:
        api.log("warning", "Telegram quiz card edit failed (answered).")
    return bool(settled), facts


async def _settle_closed(api, client, record: Dict[str, Any], payload: Dict[str, Any], lang: str) -> None:
    """A refusal naming the question closed settles the card on that host fact, never on an answer."""
    if str(payload.get("state") or "") == "closed":
        fact = {**payload, "task_id": record.get("task_id"), "quiz_id": record.get("quiz_id")}
        await follow_lifecycle(api, fact, lang, client_factory=lambda: client)


async def _tell_outcome(api, client, record: Dict[str, Any], status: int, payload: Dict[str, Any],
                        outcome: str, chat_id: int, lang: str) -> None:
    """Settle the card on the host's record and say a problem once, as one message: a conflict naming
    the recorded answer, a closed question, a refusal, an unconfirmed answer, or a card that could not
    be updated (that line joins a conflict's own rather than adding a second message)."""
    texts = _texts(lang)
    if outcome in ("accepted", "conflict"):
        settled, facts = await _settle_answer(api, client, record, payload, lang)
        lines = [_lost(record, facts, lang)] if outcome == "conflict" else []
        if not settled:
            lines = (lines or [_receipt(facts, payload.get("answered_after_terminal") is True, lang)]) + [texts["not_updated"]]
    elif outcome == "unreachable":
        lines = [_LOCALIZED_TEXTS[lang]["update_failed"]]
    else:
        lines = [texts["closed"] if outcome == "closed" else _refusal_text(status, lang)]
    if lines:
        try:
            await client.send_message(chat_id, "\n".join(lines), parse_mode="")
        except TelegramBindingChanged:
            raise
        except Exception as exc:
            api.log("warning", f"Telegram quiz notice failed ({type(exc).__name__}).")
    if outcome == "closed":
        await _settle_closed(api, client, record, payload, lang)


async def answer_from_callback(
    api, client, cb_data: str, *, cb_id: str, request_key: str, lang: str, post: HostPost,
) -> None:
    """A tapped option → the decision ingress; the toast and the card tell the host's record, and a
    problem also gets its one message, as a text answer does (``_tell_outcome``)."""
    parts = str(cb_data or "").split(":")
    record = _tapped_card(api, client.bot_id, parts[1]) if len(parts) == 3 else None
    try:
        index = int(parts[2]) if len(parts) == 3 else -1
    except ValueError:
        index = -1
    options = list((record or {}).get("options") or [])
    if record is None or not 0 <= index < len(options):
        await client.answer_callback_query(cb_id, text=_texts(lang)["gone"])
        return
    status, payload = await _deliver(api, post, record, option_index=index, comment="", request_key=request_key,
                                     bot=client.bot_id)
    outcome = _outcome(status, payload, {"answered_index": index})
    late = payload.get("answered_after_terminal") is True
    if outcome == "accepted":
        token = mint_token(str(record.get("task_id") or ""), str(record.get("quiz_id") or ""))
        toast = "✅ " + _receipt(merge_answer_facts(quiz_for_token(api, client.bot_id, token) or record, payload), late, lang)
    else:
        texts = _texts(lang)
        toast = (texts["already"] if outcome == "conflict" else texts["closed"] if outcome == "closed"
                 else _refusal_text(status, lang))
    await client.answer_callback_query(cb_id, text=toast)
    # The card settles on the RECORDED answer: a first-wins loser learns the whole winner.
    await _tell_outcome(api, client, record, status, payload, outcome, int(record.get("chat_id") or 0), lang)


async def answer_from_reply(
    api, client, record: Dict[str, Any], answer_text: str, *,
    chat_id: int, request_key: str, lang: str, post: HostPost, receive=None, excerpt: Optional[Mapping[str, Any]] = None,
) -> None:
    """A reply to the card → the owner's own verbatim answer (comment-only). The settled card is
    its receipt; one message comes only for a problem (``_tell_outcome``). A reply to a secret
    request is answered here and posted nowhere. ``receive``: the Reply carries a file, received
    and parked by this callable (``(fields, parked)``) only when the host holds no answer of this
    very request yet; it then goes with the caption as ONE answer, and a file alone answers
    without words. Telegram delivering the same update again rejoins its recorded answer instead.
    ``excerpt``: the part of the card he selected for this Reply (``telegram_inbound.selected_excerpt``)."""
    if record.get("secret"):
        await client.send_message(chat_id, _texts(lang)["secret_reply"], parse_mode="")
        return
    if record.get("ambiguous"):
        await client.send_message(chat_id, _texts(lang)["reply_held"], parse_mode="")
        return
    if receive is None:
        status, payload = await _deliver(api, post, record, option_index=None, comment=answer_text,
                                         request_key=request_key, bot=client.bot_id, excerpt=excerpt)
        outcome = _outcome(status, payload, {**({"comment": answer_text} if answer_text else {}), **(excerpt or {})})
        await _tell_outcome(api, client, record, status, payload, outcome, chat_id, lang)
        return
    status, payload, outcome = await _answer_with_file(api, post, record, answer_text, receive,
                                                       request_key=request_key, bot=client.bot_id, excerpt=excerpt)
    await _tell_outcome(api, client, record, status, payload, outcome, chat_id, lang)
