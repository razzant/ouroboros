"""Native Consciousness menu, using host switch facts and the ordinary owner ingress.

Fixed UI words, fixed host state lines and ordinary preview templates translate.
Older previews, composed state details and Panic prose relay as written;
Dashboard can read a slow preview longer."""
from __future__ import annotations

import asyncio
from functools import partial
import secrets

from ouroboros import consciousness_view

from .telegram_api import (
    TelegramBindingChanged, _LOCALIZED_TEXTS, _TELEGRAM_TEXT_LIMIT, _take_u16_prefix, _u16len, edit_panel,
)
from .telegram_connection import _COMMAND_MODE_FULL
from .telegram_poll_binding import InjectNotAccepted
from .telegram_i18n import drive_root, say
from .telegram_state import _load_runtime_state

_STATUS_PATH = "/api/consciousness"
_START = {"bg_start": "on", "bg_stop": "off"}
_TURN = {"bg_confirm_on": "on", "bg_confirm_off": "off"}
_SWITCH_PRESS = frozenset((*_START, *_TURN, "bg_keep"))
ACTIONS = _SWITCH_PRESS | {"bg_thoughts"}
_PLACE_NAME_UNITS = 128  # up to three names in the host line and three in the people rows
# Keep the existing short readback delay. Host queue acceptance is not confirmation of a change.
_READBACK_DELAY_SEC = 0.8
_DELIVERY_PENDING = object()  # current offer; transport has not confirmed its message yet


def is_switch_press(update: dict, owner: str) -> bool:
    """Identify this owner's switch controls without pairing, sending or changing state."""
    callback = update.get("callback_query")
    if not isinstance(callback, dict) or not callback.get("id"):
        return False
    message, sender = callback.get("message"), callback.get("from")
    chat = message.get("chat") if isinstance(message, dict) else None
    if not (owner and isinstance(chat, dict) and isinstance(sender, dict)
            and str(chat.get("id")) == str(sender.get("id")) == owner):
        return False
    prefix, _, action = str(callback.get("data") or "").strip().partition(":")
    return prefix == "cmd_act" and action.partition(":")[0] in _SWITCH_PRESS


def _gloss_line(state: dict, t) -> str:
    """The switch's gloss is one fixed host word this menu also registers as its English
    ``mind_gloss`` row, so a chosen language reads it from the memory the menu already
    uses; a reworded host gloss (a newer core) stays exactly as the host wrote it."""
    gloss = state.get("gloss")
    return t["mind_gloss"] if not gloss or gloss == _LOCALIZED_TEXTS.en["mind_gloss"] else gloss


def menu(command_mode: str, lang: str, state: dict, *, requested: bool | None = None):
    t = _LOCALIZED_TEXTS[lang]
    enabled = state.get("enabled")
    saved_on = enabled is not False and (state.get("saved_enabled") is True
                                          or (enabled is True and state.get("status") in ("starting", "stopped")))
    known = type(enabled) is bool and not saved_on
    position = state.get("position") if known or saved_on else ""
    if saved_on and (enabled is True or not position):
        position = "Saved switch: On"  # an older core may have phrased its saved On as live
    if not isinstance(position, str):
        position = ""
    fixed_positions = (
        *getattr(consciousness_view, "POSITION_WORDS", {}).values(),
        getattr(consciousness_view, "ON_WITHOUT_PLACES", None),
        getattr(consciousness_view, "SAVED_ON", None),
        *getattr(consciousness_view, "LINKED_OFF_WORDS", ()),
        getattr(consciousness_view, "UNKNOWN_OFF_WORDS", None),
    )
    if position in fixed_positions:
        position = say({"text": position}, lang) or position
    lines = [t["mind_panel_title"], _gloss_line(state, t), position or t["mind_state_unknown"]]
    detail = state.get("detail")
    if (known or saved_on) and isinstance(detail, str) and detail:
        # The skill may be newer than the core that supplies these words.
        fixed = getattr(consciousness_view, "FIXED_DETAILS", ())
        lines.append((say({"text": detail}, lang) or detail) if detail in fixed else detail)
    if requested is not None and (not known or requested != enabled):
        lines.append(t["mind_turn_unconfirmed"])
    if command_mode == _COMMAND_MODE_FULL and not known:
        lines.append(t["mind_preview_door"])
    keyboard = []
    if command_mode == _COMMAND_MODE_FULL and known:
        key, action = ("btn_stop_bg", "bg_stop") if enabled else ("btn_start_bg", "bg_start")
        keyboard.append([{"text": t[key], "callback_data": f"cmd_act:{action}"}])
    keyboard.append([{"text": t["btn_back"], "callback_data": "nav:menu"}])
    return "\n".join(lines), keyboard


class PanelSession:
    """One poll binding owns the latest switch proposal and its ordered presentation jobs.

    Jobs may read facts, acknowledge a press and paint a panel. They cannot submit commands or
    advance the poll cursor. A slow Telegram edit or fallback cannot hold up further owner ingress.
    """

    def __init__(self):
        self.pending: tuple[str, str, int, int, int] | None = None  # nonce, to, chat, source, delivered
        self._order = asyncio.Lock()
        self._jobs: dict[asyncio.Task, bool] = {}  # True for ordered panel writes, False for transport ACKs

    def dismiss(self, chat_id: int, message_id: int) -> None:
        if self.pending is not None:
            _, _, chat, source, delivered = self.pending
            if chat_id == chat and message_id in (source, delivered):
                self.pending = None

    def take(self, nonce: str, to: str | None, chat_id: int, message_id: int):
        if self.pending is None or message_id <= 0:
            return None
        key, direction, chat, _, delivered = self.pending
        if (key, chat) != (nonce, chat_id) or (to is not None and to != direction):
            return None
        if not delivered:
            return _DELIVERY_PENDING
        if message_id != delivered:
            return None
        taken, self.pending = self.pending, None
        return taken

    def submit(self, api, client, *, callback_id=None, toast="", paint=None) -> None:
        async def deliver(operation, *, ordered):
            try:
                if ordered:
                    async with self._order:
                        await operation()
                else:
                    await operation()
            except TelegramBindingChanged:
                api.log("info", "Telegram panel not delivered: the bot binding changed.")
            except Exception as exc:
                subject = "panel delivery" if ordered else "Mind acknowledgment"
                api.log("warning", f"Telegram {subject} failed ({type(exc).__name__}).")

        def start(operation, *, ordered):
            job = asyncio.create_task(deliver(operation, ordered=ordered))
            self._jobs[job] = ordered
            job.add_done_callback(self._jobs.pop)

        if callback_id is not None:
            start(partial(client.answer_callback_query, callback_id, text=toast), ordered=False)
        if paint is not None:
            start(paint, ordered=True)

    async def replace(self, api, client, chat_id, message_id, text, keyboard, **format_options) -> None:
        self.dismiss(chat_id, message_id)
        if any(self._jobs.values()):
            # Navigation must not race an already queued Mind edit of this panel.
            self.submit(api, client, paint=partial(edit_panel, api, client, chat_id, message_id, text, keyboard,
                                                   **format_options))
        else:
            await edit_panel(api, client, chat_id, message_id, text, keyboard, **format_options)

    async def close(self) -> None:
        self.pending = None
        jobs = tuple(self._jobs)
        for job in jobs:
            job.cancel()
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)


async def _show_panel(api, client, chat_id, message_id, panel, lang):
    text, keyboard = panel
    if _u16len(text) > _TELEGRAM_TEXT_LIMIT:  # The owner poll's client has no origin prefix.
        # Never attach confirmation to an incomplete host preview. Show a door, not a document upload.
        t = _LOCALIZED_TEXTS[lang]
        text = t["mind_preview_in_app"]
        if _u16len(text) > _TELEGRAM_TEXT_LIMIT:
            text = _LOCALIZED_TEXTS.en["mind_preview_in_app"]
        keyboard = [[{"text": t["btn_back"], "callback_data": "nav:menu"}]]
    delivered = await edit_panel(api, client, chat_id, message_id, text, keyboard, parse_mode="")
    return delivered, keyboard


def show(panels, api, client, chat_id, message_id, command_mode, lang, *, callback_id, toast="", requested=None):
    panels.dismiss(chat_id, message_id)

    async def paint():
        if requested is None:
            # Opening the menu need not build the Dashboard's recent-wake history.
            state = (await _load_runtime_state(api, "/api/state")).get("bg_consciousness_state")
            state = state if isinstance(state, dict) else {}
        else:
            # Only a fresh read can show the new position; a publication is not a command receipt.
            await asyncio.sleep(_READBACK_DELAY_SEC)
            state = await _load_runtime_state(api, _STATUS_PATH)
        await _show_panel(api, client, chat_id, message_id, menu(command_mode, lang, state, requested=requested), lang)

    panels.submit(api, client, callback_id=callback_id, toast=toast, paint=paint)


def _short_place_name(name: str) -> str:
    if _u16len(name) <= _PLACE_NAME_UNITS:
        return name
    prefix, _ = _take_u16_prefix(name, _PLACE_NAME_UNITS - 1)
    return prefix.rstrip() + "…"


def _shorten_named_line(to, places, lines):
    """Re-render only the exact current host sentence with structured name slots."""
    localized_word = getattr(consciousness_view, "_localized_switch_word", None)
    named = getattr(consciousness_view, "_named", None)
    if not places or not lines or localized_word is None or named is None:
        return lines  # Older cores have opaque sentences and a different name formatter.
    if not all(isinstance(place, dict) for place in places):
        return lines
    facts = places if to == "off" else [place for place in places if place.get("state") == "active"]
    if not facts:
        return lines
    short = list(facts)
    # The remaining entries are counted, never rendered as name slots.
    for index, fact in enumerate(facts[:consciousness_view._NAMED]):
        name = fact.get("label") or fact.get("place_id")
        if not isinstance(name, str) or not name:
            return lines
        if (label := _short_place_name(name)) != name:
            short[index] = {**fact, "label": label}
    if short == facts:
        return lines
    word = localized_word(drive_root())
    key = "off_places" if to == "off" else "answer"
    current = word(key, n=len(facts), names=named(facts, word))
    if lines.count(current) != 1:
        return lines
    replacement = word(key, n=len(facts), names=named(short, word))
    return [replacement if line == current else line for line in lines]


def _recent_people_rows(places, t):
    # The host already ranks by recent activity. Telegram has no inline disclosure;
    # keep the visible details bounded like the host's summary.
    people = []
    for place in (places or [])[:3]:
        if isinstance(place, dict) and type(place.get("people")) is int:
            name = place.get("label") or place.get("place_id")
            if isinstance(name, str) and name:
                key = "mind_people_at_least" if place.get("people_capped") else "mind_people_count"
                people.append(t.format(key, place=_short_place_name(name), n=place["people"]))
    return [t["mind_people_week"], *people] if people else []


def _offer(to: str, preview: dict, lang: str, nonce: str):
    t = _LOCALIZED_TEXTS[lang]
    places, lines, panic = preview.get("places"), preview.get("lines"), preview.get("after_panic")
    if (preview.get("to") != to or not isinstance(lines, list) or not lines
            or not all(isinstance(line, str) for line in lines) or "places" not in preview
            or (places is not None and not isinstance(places, list))
            or (panic is not None and not isinstance(panic, dict))):
        places, lines, panic = None, None, None
    if places == [] and not panic:
        return None  # The web switch skips the question on this exact branch.
    desktop_offer = bool(panic and panic.get("choice") is True)
    after_panic_lines = getattr(consciousness_view, "after_panic_lines", None)
    if desktop_offer and after_panic_lines is not None:
        # The host appends these lines for desktop confirmation. Project the same
        # facts for a plain /bg without relaying the desktop-only handover offer.
        desktop = after_panic_lines(panic)
        prefix = lines[:-len(desktop)] if lines[-len(desktop):] == desktop else [t["mind_switch_unread"]]
        lines = [*prefix, *after_panic_lines({**panic, "choice": False})]
    title = t[f"mind_switch_{to}_title"]
    lines = _shorten_named_line(to, places, lines)
    rows = [title, *(lines or [t["mind_switch_unread"]]), *_recent_people_rows(places, t)]
    if places is None:
        rows.append(t["mind_preview_door"])
    if panic and panic.get("why") == "held":
        # This branch offers only a handover; consciousness is already on.
        rows[0] = t["mind_already_on"]
        rows.append(t["mind_desktop_only"])
        keyboard = [[{"text": t["btn_mind"], "callback_data": "nav:mind"}]]
    elif desktop_offer and after_panic_lines is None:
        # Relay the host's words unchanged but do not confirm a desktop-only offer here.
        keyboard = [[{"text": t["btn_mind"], "callback_data": "nav:mind"}]]
    else:
        keyboard = [[{"text": t[f"mind_confirm_{to}"], "callback_data": f"cmd_act:bg_confirm_{to}:{nonce}"},
                     {"text": t[f"mind_keep_{to}"], "callback_data": f"cmd_act:bg_keep:{nonce}"}]]
    return "\n".join(rows), keyboard


def _present_offer(panels, api, client, to, nonce, chat_id, message_id, panel, lang, callback_id):
    proposal = (nonce, to, chat_id, message_id, 0)
    panels.pending = proposal

    async def paint():
        if panels.pending is not proposal:
            return  # An intervening navigation or a newer offer superseded this view.
        current = None
        try:
            delivered, keyboard = await _show_panel(api, client, chat_id, message_id, panel, lang)
            keep = f"cmd_act:bg_keep:{nonce}"
            if type(delivered) is int and delivered > 0 and any(
                    button["callback_data"] == keep for row in keyboard for button in row):
                current = (*proposal[:-1], delivered)
        finally:
            if panels.pending is proposal:
                panels.pending = current  # no confirmed delivery or no controls: retire the offer

    panels.submit(api, client, callback_id=callback_id, toast=_LOCALIZED_TEXTS[lang]["mind_switch_reading"], paint=paint)


async def handle(panels, api, client, action, *, callback_id, chat_id, message_id, command_mode, lang,
                 inject_turn, confirm, panic_ahead=None):
    action, sep, nonce = action.partition(":")
    t = _LOCALIZED_TEXTS[lang]
    if action == "bg_thoughts" and not sep:  # Legacy Thoughts just refreshes.
        show(panels, api, client, chat_id, message_id, command_mode, lang, callback_id=callback_id)
        return
    if command_mode != _COMMAND_MODE_FULL:
        panels.submit(api, client, callback_id=callback_id, toast=t["restricted_safe"])
        return
    if (action in _START or action in _TURN) and panic_ahead is not None and await panic_ahead():
        panels.pending = None
        panels.submit(api, client, callback_id=callback_id, toast=t["mind_switch_expired"])
        return  # Do not read, turn, or defer an older switch press across the owner's stop.
    taken = None
    if action in _START and not sep:
        to = _START[action]
        panels.pending = None
        preview = await _load_runtime_state(api, _STATUS_PATH, params={"switch": to, "localized": "1"})
        nonce = secrets.token_hex(8)
        offer = _offer(to, preview, lang, nonce)
        if offer is not None:
            _present_offer(panels, api, client, to, nonce, chat_id, message_id, offer, lang, callback_id)
            return
    else:
        to = _TURN.get(action)
        if action in _TURN or action == "bg_keep":
            taken = panels.take(nonce, to, chat_id, message_id)
        if taken is _DELIVERY_PENDING:
            panels.submit(api, client, callback_id=callback_id, toast=t["mind_switch_opening"])
            return  # no deferred command; only a later press on the confirmed message may act
        if taken is None:
            panels.submit(api, client, callback_id=callback_id, toast=t["mind_switch_expired"])
            return
        if action == "bg_keep":
            show(panels, api, client, chat_id, message_id, command_mode, lang,
                 callback_id=callback_id, toast=t["mind_switch_kept"])
            return
    try:
        await inject_turn("/bg start" if to == "on" else "/bg stop")
    except InjectNotAccepted:
        # The host proved no effect; the poller's ordinary redelivery may try this press again.
        if taken is not None:
            panels.pending = taken
        raise
    confirm()  # Only ingress sees the command's effect; asynchronous presentation never replays it.
    show(panels, api, client, chat_id, message_id, command_mode, lang,
         callback_id=callback_id, toast=t["mind_turn_requested"], requested=to == "on")
