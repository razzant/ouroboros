"""Who becomes the Telegram bridge's owner: the setup wizard's one-time link, else the first private writer.

The setup wizard's card (DESIGN «Phone via Telegram», ``ouroboros/onboarding_connections.py``) shows a QR of
``https://t.me/<bot>?start=<code>`` and, once the owner finishes setup, gives the code to this skill's
``settings/save`` route, which keeps only its SHA-256 (``TELEGRAM_PAIRING_DIGEST``). Until that post lands the core's
starter record still holds it (``awaited_code_digest``), so the bridge knows a link waits from its first poll. A record
that exists but cannot be read or verified names ``UNVERIFIED_LINK``. A nonempty link field in this skill's settings
must be a lowercase SHA-256 digest; a malformed value defers new bindings just like an unreadable record
(``link_unknown``). A chat already bound stays bound.
(``scripts/telegram_settings.py`` keeps the digest; it repeats the code's form because the companion imports it alone.)

While a link waits, only a private ``/start <that code>`` makes its chat the owner chat (``TELEGRAM_CHAT_ID``); any other
private message is answered and binds nobody. A binding spends the link: the same write clears the posted digest and
keeps the digest of the wizard's link it found waiting, or of the posted one where the wizard's record confirms none
(``TELEGRAM_PAIRING_SPENT``; the core's record of a card may keep that digest, and this mark is what ends it). The
owner's own local Save of an owner chat spends it too, decided on the settings inside their lock, so a link shown once
never waits again beside a later choice. Where no link waits (none was ever shown, as
on a server, Docker or an older install, or the one shown was spent), the owner's rule of 2026-09-02 holds: the first
private writer is the owner. Binding is the skill's own settings write, decided inside the settings lock on the
settings as they stand there (``binding_patch``): an owner chat bound meanwhile is never replaced;
the core's emergency door needs no step of its own (``ouroboros.server_control.PanicIngress`` admits a positive
private sender while its owner slot is free), so the first /panic from the bound chat stops in every command mode.

``bot_identity`` is the card's token check and stays stdlib-only at import: the host loads this file by path from the
app's own copy of the skill, whether the bridge runs or not.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import urllib.error
import urllib.request
from typing import Any, Optional

DIGEST_KEY = "TELEGRAM_PAIRING_DIGEST"
SPENT_KEY = "TELEGRAM_PAIRING_SPENT"  # the wizard's link a binding consumed: never awaited again
_LINK = re.compile(r"[0-9a-f]{64}")  # a code's SHA-256 as the wizard's record names it
CODE_FIELD = "TELEGRAM_PAIRING_CODE"  # what the wizard's post names; never stored as such
OWNER_KEY = "TELEGRAM_CHAT_ID"
CLOUD_API_BASE = "https://api.telegram.org"
_CODE = re.compile(r"[A-Za-z0-9_-]{22,64}")  # what the wizard mints, within what a start parameter carries
_TOKEN = re.compile(r"\d{1,20}:[A-Za-z0-9_-]{1,128}")
_START = re.compile(r"/start(?:@[A-Za-z0-9_]{1,64})?(?:\s+(\S+))?\s*", re.IGNORECASE)
_MAX_ANSWER = 65536


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:  # a token never follows a redirect
        return None


def bot_identity(token: Any, api_base: Any = None, *, timeout: float = 8.0) -> dict:
    """Which bot ``token`` names: ``{"ok": True, "username": …}``, ``{"ok": False, "cause": "refused"}`` when Telegram
    rejected it, or ``{"ok": False, "cause": "unreachable"}``. One bare ``getMe``; the answer carries neither the token
    nor the address, and nothing is logged or written."""
    token = str(token or "").strip()
    if not _TOKEN.fullmatch(token):
        return {"ok": False, "cause": "refused"}
    base = str(api_base or CLOUD_API_BASE).rstrip("/")
    opener = urllib.request.build_opener(_NoRedirect)  # env proxies apply as for any urllib request
    try:
        with opener.open(f"{base}/bot{token}/getMe", timeout=timeout) as answer:
            body = json.loads(answer.read(_MAX_ANSWER).decode("utf-8"))
    except urllib.error.HTTPError as refused:
        return {"ok": False, "cause": "refused" if refused.code in (401, 403, 404) else "unreachable"}
    except Exception:  # noqa: BLE001 — any transport or parse failure: Telegram could not be asked from here
        return {"ok": False, "cause": "unreachable"}
    username = str(((body or {}).get("result") or {}).get("username") or "") if isinstance(body, dict) else ""
    if not (isinstance(body, dict) and body.get("ok") is True and re.fullmatch(r"[A-Za-z0-9_]{5,64}", username)):
        return {"ok": False, "cause": "unreachable"}
    return {"ok": True, "username": username}


def start_payload(text: Any) -> Optional[str]:
    """``None`` for anything but ``/start``; ``""`` for a bare Start or a payload that is no code; else the code."""
    match = _START.fullmatch(str(text or "").strip())
    if match is None:
        return None
    payload = match.group(1) or ""
    return payload if _CODE.fullmatch(payload) else ""


def digest(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _awaited_by_setup(data_dir: Any) -> Optional[str]:
    """The digest of the link the wizard showed and still holds for this skill (before its post lands), or None."""
    try:
        from ouroboros.onboarding_connections import awaited_code_digest
    except ImportError:  # an older core: the post is the only carrier
        return None
    return awaited_code_digest(data_dir, "telegram")


def awaited_setup_link(api) -> Optional[str]:
    """The digest of the wizard's link still held for this skill, read from the core's record, or None."""
    from .telegram_state import _data_dir

    return _awaited_by_setup(_data_dir(api))


def link_unknown(setup: Optional[str], settings: dict) -> bool:
    """A present link must be verifiable. None from the wizard, and a missing or empty-string skill field, denote
    absence. Any other value must be a lowercase SHA-256 hex digest."""
    if setup is not None and not (isinstance(setup, str) and _LINK.fullmatch(setup)):
        return True
    for key in (DIGEST_KEY, SPENT_KEY):
        value = settings.get(key, "")
        if not isinstance(value, str) or (value != "" and not _LINK.fullmatch(value)):
            return True
    return False


def waiting_links(setup: Optional[str], settings: dict) -> set:
    """The digests a private ``/start`` may bind with: the wizard's link and the code its post armed in the skill's
    settings, except the one a binding already spent (a post landing after a later unbind brings that same code)."""
    spent = str(settings.get(SPENT_KEY) or "").strip()
    return {value for value in (setup, str(settings.get(DIGEST_KEY) or "").strip()) if value and value != spent}


def spent_by_binding(setup: Optional[str], current: Optional[dict] = None) -> dict:
    """What a binding writes beside the owner chat: the posted code is gone and the link found waiting is spent: the
    wizard's, else the one ``current`` (the settings inside their lock) holds armed. An unverified record or a malformed
    field names no link, and the spent mark that stands is then kept."""
    spent = next((value for value in (setup, (current or {}).get(DIGEST_KEY))
                  if isinstance(value, str) and _LINK.fullmatch(value)), None)
    return {DIGEST_KEY: "", **({SPENT_KEY: spent} if spent else {})}


def unbound_private(text: Any, waiting: set) -> str:
    """For a private message while no owner chat is bound: ``"bind"`` when this chat becomes the owner (the waiting
    link's own code, or the first writer where no link waits: ``waiting`` empty), else ``"wait"``."""
    if not waiting:
        return "bind"
    payload = start_payload(text)
    return "bind" if payload and digest(payload) in waiting else "wait"


def saved_api_base(state_dir: Any) -> Optional[str]:
    """The card's ``api_base`` reader: the Bot API server this skill's own settings name (a self-hosted one), else
    None for Telegram's cloud. Stdlib only; a reader that raises asks nobody."""
    path = pathlib.Path(state_dir) / "settings.json"
    if not path.is_file():
        return None
    base = str((json.loads(path.read_text(encoding="utf-8")) or {}).get("TELEGRAM_API_BASE") or "").strip()
    # The poller's own rule (telegram_settings.validate_telegram_api_base): an origin with no path, query, fragment
    # or credentials, a service name such as telegram_bot_api:8081 included. A name in another script asks the cloud:
    # this stdlib check cannot address it, and Telegram's own Bot API knows the bot by the same token.
    return base.rstrip("/") if base.isascii() and re.fullmatch(r"https?://[^/\s?#@]+/?", base) else None


def binding_patch(current: dict, text: Any, setup: Optional[str], chat_id: int) -> Optional[dict]:
    """The settings write that makes ``chat_id`` the owner chat, decided on the settings as they stand inside their
    lock (``merge_settings_if``), or None to write nothing: an owner chat already bound there (a local Save, or another
    binding, that landed after the caller's read) is never replaced, and a link still waiting there binds only with its
    own code. One write binds and spends: the link found waiting never becomes a second way in after a later unbind.
    While a link is unknown (``link_unknown``) nothing binds, not even a posted code."""
    if str(current.get(OWNER_KEY) or "").strip() or link_unknown(setup, current):
        return None
    if unbound_private(text, waiting_links(setup, current)) != "bind":
        return None
    return {OWNER_KEY: str(chat_id), **spent_by_binding(setup, current)}


async def bind_unbound(api, client, update: dict, chat_id: int, lang: str) -> bool:
    """The bridge's owner rule for a private update while its batch read no owner chat (the caller checked private and
    positive): bind ``chat_id`` when ``binding_patch`` says so inside the settings lock; True too when the chat bound
    meanwhile is this one. A chat another write bound first stays the owner and this writer is not told to pair; else
    a writer learns that the bot waits for its owner's link and nobody is bound. Bridge-side only: its imports stay
    inside so the card's ``bot_identity`` loads by path."""
    from ..scripts.telegram_settings import merge_settings_if
    from .telegram_api import _LOCALIZED_TEXTS
    from .telegram_state import _data_dir

    state_dir = pathlib.Path(api.get_state_dir())
    callback = bool(update.get("callback_query"))
    text = None if callback else (update.get("message") or {}).get("text")
    # The wizard's record first, then the skill's settings (read again inside the lock): its post writes the settings
    # before it leaves the record, so this order cannot miss a code moving between them.
    setup = _awaited_by_setup(_data_dir(api))
    applied, current = merge_settings_if(state_dir, lambda settings: binding_patch(settings, text, setup, chat_id), api)
    if applied is not None:
        return True
    owner = str(current.get(OWNER_KEY) or "").strip()
    if owner:
        return owner == str(chat_id)
    if not callback:
        await client.send_message(chat_id, _LOCALIZED_TEXTS[lang].format("pairing_waits", chat_id=chat_id))
    return False


__all__ = ["CODE_FIELD", "DIGEST_KEY", "OWNER_KEY", "SPENT_KEY", "awaited_setup_link", "bind_unbound", "binding_patch",
           "bot_identity", "digest", "link_unknown", "saved_api_base", "spent_by_binding", "start_payload",
           "unbound_private", "waiting_links"]
