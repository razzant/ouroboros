"""The poller's binding to a Bot API server: which server, and where it is in its queue.

Every server keeps its own update queue and numbering, so an offset is meaningful only
on the server it came from: carried to another server it could confirm (delete) that
server's unseen updates or skip past them. A cursor saved for another base therefore
starts the current server at offset 0. The old server is never contacted: the owner may
have called logOut or close there, and any request would launch the bot on it again.

A server answering offset 0 may still return the last batch this bridge handled there
but had not yet confirmed: after a return to it, or when two spellings of the base reach
one server (127.0.0.1 and localhost). The cursor keeps the identities of the last handled
batch of each recent server (chat and message ID, callback query ID: the same on every
server, never reused), so such a replay is confirmed without being handled again.

A server also keeps one queue per bot, so the cursor names the bot it belongs to: the
numeric ID that opens every token (``<bot id>:<secret>``), never the secret part. Another
bot starts from its oldest update with no replay history, since its message IDs may
repeat the old bot's; a rotated token of the same bot keeps its position. A file saved
before the cursor named its bot keeps its offset: which bot it came from is unknown.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

from ..scripts.telegram_settings import telegram_api_base, telegram_files_dir, validate_telegram_api_base

CLOUD_BASE = validate_telegram_api_base("")
_RECENT_SERVERS = 4
_PARK_CHECK_SEC = 5.0
_MAX_GROUP_WRITES = 4  # bound group disk waits before the next Bot API poll
_PANIC_PEEK_SEC = 1.0  # how soon a Panic sent while a batch is being handled is heard; Telegram has no push


class InjectNotAccepted(RuntimeError):
    """The same update comes again: this attempt sent nothing, the host proves that it kept nothing of it, or no answer
    came about a message the host knows by its id."""

    reply_observation: dict | None = None  # a Reply whose source was seen before its host lookup could finish
    unanswered: float = 0.0  # how long this attempt waited for an answer that did not come


class HostAnswered(RuntimeError):
    """The host's own answer, neither its acceptance nor ``not_accepted``; ``code`` as it named it."""

    def __init__(self, status: int, code: object = ""):
        super().__init__(f"Host inject returned HTTP {status}")
        self.status, self.code = status, str(code or "")


class HostStopping(Exception):
    """The host confirmed the owner's Panic: this generation of the app is ending, and takes nothing more."""


def taken(answer: tuple[int, dict]) -> tuple[int, dict]:
    """A host answer, unless it says that this request wrote and started nothing: then its update is delivered again."""
    if answer[1].get("code") == "not_accepted":
        raise InjectNotAccepted(str(answer[1].get("error") or "The host did not take this request"))
    return answer


def saved_server(api) -> tuple[str, str | None]:
    """The saved Bot API server origin and its file store, read fresh for every client."""
    state_dir = Path(api.get_state_dir())
    return telegram_api_base(state_dir), telegram_files_dir(state_dir)


def server_fingerprint(api, token: str | None = None):
    """The token and saved server a client is built from: local reads, no request.

    ``token`` is the bridge's accepted token (lib/telegram_token.py); without it the saved one is
    read once. None without a token or a readable saved server: neither says the settings changed.
    """
    try:
        if token is None:
            from .telegram_token import TOKEN_KEY, read_token_state

            token = str((read_token_state(api).get("values") or {}).get(TOKEN_KEY) or "").strip()
        return (token, saved_server(api)) if token else None
    except Exception:
        return None


def bot_id(token: str) -> str:
    """The bot's numeric ID from its token, or "" when the token has none."""
    head = str(token or "").split(":", 1)[0].strip()
    return head if head.isdigit() else ""


_NO_READING = {  # why a parked poller has nothing to compare; logged when the reason changes
    "missing": ("info", "Telegram bot token was cleared while polling waits; still waiting for a saved one."),
    "unreadable": ("warning", "Telegram settings could not be read while polling waits; still waiting."),
}
_TOKENLESS = {"missing": "missing", "unknown": "unreadable"}  # a binding holding no token, by its state


async def park_until_settings_change(api, fingerprint, binding=None) -> None:
    """After a permanent rejection ask that origin nothing more until a Save changes it.

    Parking instead of raising keeps the supervised poller alive: its restarts would run
    out, and a corrected Save would then find no poller. ``binding`` is the bridge's token
    binding (lib/telegram_token.py): its accepted token is compared, and its state tells a
    cleared token from settings that cannot be read. Neither says the settings changed, so
    only a successful read that differs from ``fingerprint`` ends the wait. A line is logged
    when the reason changes; the same reason again, even after an unchanged reading, stays quiet.
    """
    said = ""
    while True:
        token = None if binding is None else binding.snapshot()[0]
        current = server_fingerprint(api, token)
        if current is not None and current != fingerprint:
            break
        # No token in force says why by the binding's state (a closing one says nothing); a token
        # without a reading means the saved settings could not be read.
        reason = "" if current is not None else _TOKENLESS.get(binding.state, "") if token == "" else "unreadable"
        if reason and reason != said:
            said = reason
            api.log(*_NO_READING[reason])
        await asyncio.sleep(_PARK_CHECK_SEC)
    api.log("info", "Telegram settings changed after a rejection; polling resumes.")


def update_key(update: dict) -> str:
    """One Telegram event's identity on any server; empty when it carries none."""
    callback = update.get("callback_query") or {}
    if callback.get("id"):
        return f"cb:{callback['id']}"
    message = update.get("message") or {}
    chat_id = (message.get("chat") or {}).get("id")
    return f"m:{chat_id}:{message['message_id']}" if chat_id and message.get("message_id") else ""


class PollCursor:
    def __init__(self, path: Path, base: str, bot: str = ""):
        self.path, self.base, self.bot, self.offset = Path(path), CLOUD_BASE, "", 0
        self._handled: dict[str, list[str]] = {}
        self._early: dict[str, dict[str, int]] = {}
        self._held: dict[str, dict] = {}
        self.owner = ""  # the bound owner's chat, as the batch in hand knows it
        self.panic: dict = {}  # their newest Panic this reader saw: nothing they sent before it goes on
        self.said_under = 0  # the Panic whose line about that the phone has
        self.said_waits = ""  # the Panic whose line that nobody took it yet the phone has
        self.waited, self.told = 0.0, False  # how long the update the host does not take has waited, and that the phone knows
        self.asking = False  # a Panic is on its way to the host now
        self._group_periods: dict[str, dict[str, dict | None]] = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.offset = int(data.get("offset") or 0)
            # A file without a base predates server binding: it was the cloud's.
            self.base = str(data.get("base") or CLOUD_BASE)
            self.bot = str(data.get("bot") or "")
            self._handled = {str(key): [str(item) for item in value]
                             for key, value in dict(data.get("handled") or {}).items()}
            self._early = {base: {key: int(uid) for key, uid in items.items()}
                           for base, items in dict(data.get("early") or {}).items()}
            self._held = {base: item for base, item in dict(data.get("held") or {}).items()
                          if isinstance(item.get("target"), dict)}
            self._group_periods = {base: {uid: period for uid, period in items.items()
                                          if uid.isdecimal() and (period is None or isinstance(period, dict))}
                                   for base, items in dict(data.get("group_periods") or {}).items()
                                   if isinstance(items, dict)}
        except Exception:
            pass
        self.follow(base, bot)

    def follow(self, base: str, bot: str = "") -> None:
        """Bind to ``base`` and ``bot``; a different server or bot starts from its own oldest update."""
        if bot and self.bot and bot != self.bot:
            self.base, self.offset, self._handled = base, 0, {}
            self._early, self._held, self._group_periods = {}, {}, {}
            self.panic = {}
        elif base != self.base:
            self.base, self.offset, self.panic = base, 0, {}
        self.bot = bot or self.bot

    def is_replay(self, update: dict) -> bool:
        key = update_key(update)
        return bool(key) and any(key in keys for keys in (*self._handled.values(), *self._early.values()))

    def remember_early(self, update: dict) -> None:
        if (key := update_key(update)) and (uid := int(update.get("update_id") or 0)) > 0:
            self._early.setdefault(self.base, {})[key] = uid

    def keep(self) -> None:
        """Save what is remembered now; the position and its handled updates stay as they are."""
        self.save(self.offset, self._handled.get(self.base, []))

    def before_panic(self, update: dict) -> bool:
        return 0 < int(update.get("update_id") or 0) < int(self.panic.get("update_id") or 0)

    def held_target(self, update: dict):
        key = update_key(update)
        return next((held["target"] for held in self._held.values() if key and held.get("key") == key), None)

    def hold_target(self, update: dict, target: dict) -> None:
        self._held[self.base] = {"key": update_key(update), "update_id": update["update_id"], "target": target}

    def retire_target(self, key: str) -> None:
        if key:
            self._held = {base: held for base, held in self._held.items() if held.get("key") != key}

    def defer_group(self, update: dict, period: dict | None) -> bool:
        """Keep the original observation with an unconfirmed update, including None (no consent)."""
        uid = update.get("update_id")
        if type(uid) is int and uid > 0:
            pending = self._group_periods.setdefault(self.base, {})
            if str(uid) not in pending:
                pending[str(uid)] = period
                return True
        return False

    def note_groups(self, updates, period: dict | None) -> bool:
        """Whether any group update among these was seen for the first time (``defer_group``)."""
        from .telegram_group_feed import group_chat

        return any([self.defer_group(update, period) for update in updates if group_chat(update) is not None])

    def group_period(self, update: dict, current: dict | None) -> dict | None:
        return self._group_periods.get(self.base, {}).get(str(update.get("update_id")), current)

    def save(self, offset: int, handled: list[str]) -> None:
        self.offset = offset
        if int(self.panic.get("update_id") or 0) < offset:
            self.panic = {}  # everything sent before it is confirmed, and a server may number anew
        self._handled.pop(self.base, None)
        self._handled[self.base] = [key for key in handled if key]
        self._handled = dict(list(self._handled.items())[-_RECENT_SERVERS:])
        if self.base in self._early:
            self._early[self.base] = {key: uid for key, uid in self._early[self.base].items() if uid >= offset}
        self._early = {base: items for base, items in self._early.items() if items and base in self._handled}
        if self._held.get(self.base, {}).get("update_id", offset) < offset:
            self._held.pop(self.base, None)
        self._held = {base: item for base, item in self._held.items() if base in self._handled}
        if self.base in self._group_periods:
            self._group_periods[self.base] = {uid: period for uid, period in self._group_periods[self.base].items()
                                              if int(uid) >= offset}
        self._group_periods = {base: items for base, items in self._group_periods.items()
                               if items and base in self._handled}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"offset": offset, "base": self.base, "bot": self.bot, "handled": self._handled,
                                   **({"early": self._early} if self._early else {}),
                                   **({"held": self._held} if self._held else {}),
                                   **({"group_periods": self._group_periods} if self._group_periods else {})}),
                       encoding="utf-8")
        tmp.replace(self.path)


async def _from_owner(authorize, api, client, update, owner, lang) -> bool:
    """Whether a lookahead may count this update as the bound owner's. One whose ids cannot be read is nobody's here,
    and its own turn reports it; a token change or a cancellation is never read as "nobody"."""
    from .telegram_api import TelegramTokenMissing

    try:
        return bool(await authorize(api, client, update, owner, lang))
    except TelegramTokenMissing:
        raise  # a ValueError too, but it means a wait for a token
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False


async def panic_here(user_id: int, chat_id: int) -> bool | None:
    """The emergency door of the process this bridge runs in, with the same owner check, for a Panic its Host Service
    did not decide: an ordinary restart closes that first, a busy server loop answers late, and its own code can fail.
    True once the stop it started is saved, None while that is not confirmed, False where it started none."""
    try:
        from ouroboros.server_control import loaded_bridge, panic_input_confirmed, request_panic

        if not request_panic(loaded_bridge(), "/panic", source="skill:telegram", user_id=user_id, chat_id=chat_id,
                             evidence={"ingress": "telegram", "owner_surface": "unknown", "skill_name": "telegram"}):
            return False
    except Exception:
        return False
    return await panic_input_confirmed() or None


async def _say_under(client, update: dict, lang: str, key: str) -> None:
    """One line of this bridge to the owner, as a Reply to their message ``update``."""
    from .telegram_api import _LOCALIZED_TEXTS

    message = update.get("message") or {}
    await client.call("sendMessage", data={
        "chat_id": str((message.get("chat") or {}).get("id")), "text": _LOCALIZED_TEXTS[lang][key],
        "reply_to_message_id": message.get("message_id"), "allow_sending_without_reply": "true"})


async def fresh_panic(api, client, updates, cursor, lang, *, authorize, is_panic, panic_is_current=None) -> dict | None:
    """The bound owner's first private Panic among ``updates`` that this start has not asked yet. It compares ids and
    binds nobody: without an owner its own turn pairs first."""
    from .telegram_group_feed import group_chat

    for update in updates if cursor.owner else ():
        if (update.get("callback_query") or group_chat(update) is not None or not is_panic(update)
                or not await _from_owner(authorize, api, client, update, cursor.owner, lang)):
            continue
        cursor.panic = update
        if update_key(update) and not cursor.is_replay(update) and (panic_is_current is None or panic_is_current(update)):
            return update
    return None


async def ask_panic(api, client, update, cursor, command_mode, lang, *, on_message) -> None:
    """That Panic to the host, once: ``HostStopping`` when the host is stopping, ``InjectNotAccepted`` when it did not
    take it, so it is asked again and the phone hears that it waits, and then that it was taken. Confirms no update."""
    key, asked, stops = update_key(update), True, False
    cursor.asking = True
    try:
        stops = await on_message(api, client, update, int(update.get("update_id") or 0), command_mode, lang) is True
    except InjectNotAccepted:
        asked = False
        if cursor.said_waits != key:
            cursor.said_waits = key
            with contextlib.suppress(Exception):
                await _say_under(client, update, lang, "panic_waits")
        raise
    finally:
        cursor.asking = stops  # a stopping app is asked for nothing more, also while the phone hears so
        if asked:  # never sent a second time
            cursor.remember_early(update)
        with contextlib.suppress(OSError):  # a full disk forgets this, never the stop
            cursor.keep()
    if stops:
        if cursor.said_waits == key:
            with contextlib.suppress(Exception):
                await _say_under(client, update, lang, "panic_taken")
        raise HostStopping


def panic_peek(api, client, cursor, command_mode, lang, *, receive, on_message, **owner):
    """``with_panic_watch``'s two steps. ``look`` reads what waits at Telegram from the same position, so it confirms
    nothing and every unfinished update comes back with the next poll; ``receive``: those updates and the group consent
    they met. ``ask`` hands on the Panic it found."""
    failing = False

    async def look() -> dict | None:
        nonlocal failing
        if cursor.asking:
            return None  # one is on its way to the host now
        try:
            received, period = await receive()
            seen = cursor.note_groups(received, period)
            panic = await fresh_panic(api, client, received, cursor, lang, **owner)
            if seen and panic is None:  # what a group wrote keeps this consent also after a restart
                cursor.keep()
            return None if cursor.asking else panic
        except Exception as exc:  # the batch goes on: its own requests meet the same failure and decide what it means
            if not failing:
                api.log("info", f"Telegram could not be asked for a Panic beside this batch ({type(exc).__name__}).")
            failing = True
            return None

    return look, lambda panic: ask_panic(api, client, panic, cursor, command_mode, lang, on_message=on_message)


async def with_panic_watch(batch, peek, *, cut):
    """One received batch, or the pause after it. While it takes longer than a moment (a file, a slow host), Telegram is
    asked for a Panic sent meanwhile: it has no push, and this reader is its only one. That Panic ends the batch before
    it is asked (``cut``: what the batch then comes to): nothing sent before it goes on beside it, and the update in hand
    stays unconfirmed. ``HostStopping`` once the host is stopping; else the next poll goes on, a Panic nobody took first."""
    look, ask = peek
    work = asyncio.ensure_future(batch)
    try:
        while not (await asyncio.wait({work}, timeout=_PANIC_PEEK_SEC))[0]:
            if (panic := await look()) is not None:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
                with contextlib.suppress(InjectNotAccepted):
                    await ask(panic)
                return cut() if work.cancelled() else work.result()
        return work.result()
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)


async def rest(cursor, client, waiting, lang, *, idle: float, again: float, told_after: float) -> None:
    """The pause before the next poll. An update the host did not take (``waiting``) is asked again after ``again``; once
    it has waited ``told_after``, the phone hears that, once. A Panic's own line says so at once (``ask_panic``)."""
    if not waiting:
        cursor.waited, cursor.told = 0.0, False
        return await asyncio.sleep(idle)
    from .telegram_api import _LOCALIZED_TEXTS

    cursor.waited += again
    if cursor.waited >= told_after and not cursor.told and waiting is not cursor.panic and cursor.owner:
        cursor.told = True
        with contextlib.suppress(Exception):
            await client.send_message(int(cursor.owner), _LOCALIZED_TEXTS[lang]["message_waits"])
    await asyncio.sleep(again)


async def handle_poll_batch(api, client, updates, cursor, binding, generation, pinned_chat, max_updates, command_mode,
                            lang, *, authorize, is_panic, on_message, on_callback, on_group=None,
                            group_period=None, panic_is_current=None) -> tuple[dict | bool, str]:
    """Confirm updates in order, the bound owner's fresh Panic before all of them (``ask_panic``).

    ``on_group`` takes a group or supergroup update (lib/telegram_group_feed.py) before the owner authorizer, which
    never sees it: it is never an owner control, Panic included. Past the group write limit the offset stops at the
    first group update left, so no later offset confirms it; private updates keep their order and are remembered as
    early replays (``remember_early``), so the next delivery gives the groups their turn and repeats no control.
    Groups held by either limit keep their first observed period in the normal cursor save.

    A Panic the host refused before taking it holds the batch: it is asked again first. A Panic it confirmed ends the
    batch (``HostStopping``): the app is stopping. What the owner sent before a Panic and the host had not taken by then
    comes again after the next start and starts nothing, a press included: one line under that Panic says to send it
    again if it is still wanted. Returns the update the host did not take, else False, and the language.

    A failure before its update's sender is known leaves only its class name. That line, and the line for an update
    left for redelivery, are logged after this batch's commands and cursor save: ``api.log`` is a synchronous write,
    and the owner's Panic may be waiting behind it."""
    from .telegram_api import TelegramBindingChanged, _LOCALIZED_TEXTS, is_transient_telegram_error
    from .telegram_group_feed import group_chat

    cursor.owner = pinned_chat
    offset, handled, deferred = cursor.offset, [], False
    group_deferred = on_group is not None and cursor.note_groups(updates, group_period)  # kept with whatever is left
    panic = await fresh_panic(api, client, updates, cursor, lang, authorize=authorize, is_panic=is_panic,
                              panic_is_current=panic_is_current)
    if panic is not None:
        try:
            await ask_panic(api, client, panic, cursor, command_mode, lang, on_message=on_message)
        except InjectNotAccepted:
            return panic, lang
    frozen = False  # a group update of this batch was left: no later item may confirm past it
    group_writes, stopping, late_logs = 0, False, []

    def failure_log(name):
        return "warning", f"Telegram update processing failed ({name})."

    async def held_under_panic():
        if cursor.said_under == cursor.panic["update_id"]:
            return
        try:
            await _say_under(client, cursor.panic, lang, "before_panic")
        except TelegramBindingChanged:
            raise
        except Exception as exc:
            if is_transient_telegram_error(exc):  # said before it is let go
                raise InjectNotAccepted("What stood before the Panic waits for its notice") from exc
            api.log("warning", f"What stood before a Telegram Panic was held without a notice ({type(exc).__name__}).")
        cursor.said_under = cursor.panic["update_id"]

    for index, update in enumerate(updates):
        if not binding.current(generation):
            break
        group = on_group is not None and group_chat(update) is not None
        replay = cursor.is_replay(update)
        key = update_key(update)
        if group and group_writes >= _MAX_GROUP_WRITES:
            frozen = True
            continue
        if deferred or index >= max_updates:
            if replay:
                handled.append(key)
            continue
        authorized_chat, confirmed, target = None, (offset, len(handled)), cursor.held_target(update)

        def confirm():
            nonlocal confirmed
            confirmed = None  # a local or host effect already happened

        def resolve_target(read):
            nonlocal target
            try:
                if target is None:
                    target = read()
                elif "pending_source" in target or "saved_target" in target:
                    target = read(target)  # recheck acceptance only for a saved observation, never a decided card
            except InjectNotAccepted as exc:
                if exc.reply_observation is not None:
                    target = exc.reply_observation
                raise
            return target

        try:
            update_id = int(update.get("update_id") or 0)
            if update_id > 0 and not frozen:
                offset = update_id + 1  # retain the existing recovery for a restarted server's numbering
            handled.append(key)
            if replay:
                cursor.retire_target(key)
                continue
            if group:
                group_writes += cursor.group_period(update, group_period) is not None
                await on_group(update)  # kept or a counted gap: confirmed either way, the owner never waits
                cursor.retire_target(key)
                continue
            authorized_chat = await authorize(api, client, update, pinned_chat, lang)
            if not authorized_chat:
                cursor.retire_target(key)
                if frozen:
                    cursor.remember_early(update)  # its refusal is not answered again at the next delivery
                continue
            pinned_chat = cursor.owner = authorized_chat
            if cursor.before_panic(update) and not is_panic(update):
                await held_under_panic()
            elif update.get("callback_query"):
                lang = await on_callback(api, client, update, pinned_chat, command_mode, lang, confirm)
            else:
                # One of an earlier start only gets its line here: a Panic sent now does not wait for that.
                cursor.asking = is_panic(update) and (panic_is_current is None or panic_is_current(update))
                stopping = await on_message(api, client, update, update_id, command_mode, lang,
                                            reply_target=resolve_target) is True
        except (TelegramBindingChanged, InjectNotAccepted) as exc:
            changed = isinstance(exc, TelegramBindingChanged)
            if confirmed is not None:
                offset, handled = confirmed[0], handled[:confirmed[1]]
                if target is not None and update_id > 0:
                    cursor.hold_target(update, target)
                    deferred = update  # save even if rotation interrupted the only update of the batch
                if not changed:
                    deferred = update
                    cursor.waited += exc.unanswered
                    late_logs.append(("info", "A Telegram update is waiting to be delivered again."))
                    continue
                api.log("info", "Telegram bot token changed while an update was handled; it stays unconfirmed.")
            elif changed:
                cursor.retire_target(key)
                api.log("info", "Telegram bot token changed after an update was applied; its reply was not sent.")
            else:
                api.log("warning", "Telegram update was not accepted after its local effect; it is not retried.")
            if changed:
                break
        except asyncio.CancelledError:  # the app is stopping: what was handled stays handled, this update comes again
            if confirmed is not None:
                offset, handled = confirmed[0], handled[:confirmed[1]]
                if target is not None and update_id > 0:
                    cursor.hold_target(update, target)
            with contextlib.suppress(OSError):  # a full disk forgets this, never the Panic that ended the batch
                cursor.save(offset, handled)
            raise
        except Exception as exc:
            if not authorized_chat:
                late_logs.append(failure_log(type(exc).__name__))
            else:
                api.log(*failure_log(type(exc).__name__))
                try:
                    await client.send_message(int(authorized_chat), _LOCALIZED_TEXTS[lang]["update_failed"])
                except Exception:
                    api.log("warning", "Telegram update failure notice could not be delivered.")
        finally:
            cursor.asking = False
        cursor.retire_target(key)
        if frozen:
            cursor.remember_early(update)
        if stopping:
            break
    if updates and (handled or deferred or offset != cursor.offset or group_deferred):
        cursor.save(offset, handled)
    if stopping:
        raise HostStopping
    for line in late_logs:
        api.log(*line)
    return deferred, lang
