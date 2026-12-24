"""A built-in skill's declared connection card in the setup wizard (DESIGN §7, CLIENT_CONTRACT §12).

A skill shipped with the app may declare ``connection_card`` in its ``SKILL.md``: which of its ``secret_fields`` holds
its token (``token``), a pairing link with a one-time code (``pairing.link``), where the skill keeps that code
(``pairing.code``: ``{key, store: skill_settings, route}``: the skill's own settings, never the core's), the
stdlib-only function that names the account a token belongs to (``pairing.identity``, ``path.py:function`` inside the
skill) and, optionally, the one that names the server it should ask (``pairing.api_base``, given the skill's state
directory), the card's own words and options the skill keeps in its own settings too. Nothing here knows a service. The
host:

- carries the card on the skill's starter item (``starter_connection``), saying where the install grants nothing on
  its own, so the skill starts only once the owner allows it in Extensions;
- answers the card's token check by calling the declared function of a BUILT-IN skill only, never a hub skill's code
  before its review (``api_connection_identity``);
- adds the token alone to the completion's one settings write (``completion_settings``); the completion's route
  (``guard_completion``) refuses a card's values from the Telegram Mini App, since a code names the account's owner,
  and that write notes consent in the starter marker before its bytes land (``FinishConsent``; one for a shown code
  that cannot be noted saves nothing). After Reset only the Finish that commits
  the new selection records cards for that choice. A skill started by the write already knows the
  link it waits for (``awaited_code_digest``); the code is never written to Settings or a log. A card carries its
  code and options only when the wizard drew the QR and the link that hold that code; without them the token comes
  alone and nothing is posted;
- makes ONE post of every skill-settings value of the card (the code with the options) to the route they declare,
  from this server over loopback: the owner's local session as the route's guard reads it, reachable only from that
  recorded consent (``settle``, one run at a time), and only to the release it recorded and the installation a
  settle binds to the card before any effect (``_installation``), read again before each grant and post, checked
  again inside the lifecycle job that grants (``_expected_installation``) and by the dispatcher that serves the post
  (the live publication's generation); a starter item that ended skipped or failed retires the card and its code,
  whose digest stays the link the skill binds (``_retired``) until a binding spends it or the owner uninstalls the
  skill. Where reviewed skills are granted automatically, that policy
  covers the owner's consent too: a skill installed but not granted and on (one its own install never granted, such
  as a payload a Reset kept) gets the lifecycle's grant of what it asks, enable after grant (``_turn_on``); where they
  are not, the card grants nothing and the owner allows the skill in Extensions. It runs on events that already
  happen, never on a timer: the starter install's end, a saved completion
  (a skill already installed), the skill's extension finishing its load, and the next start. A route not serving yet
  leaves the card waiting for the next of them. The code is dropped from the record once posted or refused. Every
  outcome is recorded there; none blocks Start.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import pathlib
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.loopback_http import open_url
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

MINIAPP_HEADER = "X-Ouroboros-Telegram-MiniApp"  # the Mini App sidecar's mark (server_web.TELEGRAM_MINIAPP_HEADER)
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_KEY = re.compile(r"[A-Z][A-Z0-9_]{1,63}")
_CODE = re.compile(r"[A-Za-z0-9_-]{22,64}")  # a minted pairing code (a start parameter holds up to 64)
_DIGEST = re.compile(r"[0-9a-f]{64}")
_ACCOUNT = re.compile(r"[A-Za-z0-9_]{1,64}")
_FUNCTION = re.compile(r"((?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py):([A-Za-z_][A-Za-z0-9_]*)")
_ROUTE = re.compile(r"[a-z0-9_-]+(?:/[a-z0-9_-]+)*")
_TEXT_MAX = 200
_TOKEN_MAX = 512
_IDENTITY_TIMEOUT = 8.0  # the declared function's own transport bound; the host waits a little longer
_IDENTITY_WAIT = _IDENTITY_TIMEOUT + 4  # the host's watchdog over a whole check, its own worker's wait included
_NOT_LIVE = (0, 404, 409, 502, 503)  # the skill's route is not serving yet (or its settings are busy): wait for an event
_lock = threading.Lock()
_SETTLE = threading.Lock()  # one settle at a time: the starter's run, a completion's and a start's never post twice


def _text(value: Any, limit: int = _TEXT_MAX) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _https(value: Any) -> str:
    text = _text(value, 500)
    return text if re.fullmatch(r"https://[^\s\"'<>]+", text) else ""


def _skill_setting(raw: Any) -> Optional[Dict[str, str]]:
    """A value the skill keeps in its own settings: ``{key, route}`` when ``store`` says so, else None."""
    if not isinstance(raw, dict) or raw.get("store") != "skill_settings":
        return None
    key, route = _text(raw.get("key"), 64), _text(raw.get("route"), 64)
    return {"key": key, "route": route} if _KEY.fullmatch(key) and _ROUTE.fullmatch(route) else None


def _reference(value: Any) -> Optional[Tuple[str, str]]:
    """``path.py:function`` inside the skill as (path, function), or None when out of shape or out of the skill."""
    found = _FUNCTION.fullmatch(_text(value, 200))
    return (found.group(1), found.group(2)) if found and ".." not in found.group(1).split("/") else None


def _normalize(name: str, root: pathlib.Path, raw: Any, fields: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """The declaration the host acts on, or None when any part it needs is missing or out of shape."""
    if not isinstance(raw, dict) or not isinstance(raw.get("pairing"), dict):
        return None
    pairing = raw["pairing"]
    token, link, code = _text(raw.get("token"), 64), _https(pairing.get("link")), _skill_setting(pairing.get("code"))
    identity = _reference(pairing.get("identity"))
    base = _reference(pairing["api_base"]) if pairing.get("api_base") is not None else ()  # optional; never guessed
    if token not in fields or code is None or "{username}" not in link or "{code}" not in link:
        return None
    if identity is None or base is None:
        return None
    options = []
    for option in raw.get("options") or []:
        stored = _skill_setting(option)
        if stored is None:
            return None
        on, off = _text(option.get("on"), 32), _text(option.get("off"), 32)
        if not on or not off or on == off or not _text(option.get("label")) or stored["key"] == code["key"]:
            return None
        options.append({**stored, "label": _text(option["label"]), "on": on, "off": off,
                        "new_connection": option.get("new_connection") is True})
    steps = [{"text": _text(step.get("text")), "link": _https(step.get("link")), "action": _text(step.get("action"), 40)}
             for step in raw.get("steps") or [] if isinstance(step, dict) and _text(step.get("text"))]
    return {
        "skill": name, "token": token, "token_key": fields[token], "code": code, "link": link,
        "identity": (root / identity[0], identity[1]), "api_base": (root / base[0], base[1]) if base else None,
        "title": _text(raw.get("title")), "pitch": _text(raw.get("pitch")),
        "hint": _text(pairing.get("hint")), "note": _text(pairing.get("note")),
        "steps": steps[:8], "options": options[:4],
    }


def declared_card(name: Any) -> Optional[Dict[str, Any]]:
    """The connection card the built-in skill ``name`` declares (the app's own bundled bytes), or None."""
    from ouroboros.secret_requests import declared_secret_fields
    from ouroboros.skill_builtin import bundled_skills_dir
    from ouroboros.skill_source_catalog import read_manifest

    name = str(name or "").strip()
    if not _NAME.fullmatch(name):
        return None
    root = bundled_skills_dir() / name
    try:
        manifest = read_manifest(root)  # None for an unreadable or invalid manifest: no card
        card = (getattr(manifest, "raw_extra", None) or {}).get("connection_card")
        return _normalize(name, root, card, declared_secret_fields(manifest)) if card else None
    except Exception:  # noqa: BLE001 — a card out of shape declares no card
        return None


def starter_connection(name: Any) -> Optional[Dict[str, Any]]:
    """What the setup's Skills step shows of a built-in skill's card (``StarterConnection``): never its functions,
    its keys or its routes. ``needs_allow``: this install grants reviewed skills nothing on its own, so the skill
    starts only once the owner allows it in Extensions (the card says so where it states its outcome)."""
    from ouroboros.config import get_auto_grant_enabled

    card = declared_card(name)
    if card is None:
        return None
    return {
        "skill": card["skill"], "token": card["token"], "title": card["title"], "pitch": card["pitch"],
        "steps": card["steps"], "pairing": {"link": card["link"], "hint": card["hint"], "note": card["note"]},
        "options": [{key: option[key] for key in ("key", "label", "on", "off", "new_connection")}
                    for option in card["options"]],
        "needs_allow": not get_auto_grant_enabled(),
    }


def card_keys(name: Any) -> Tuple[str, ...]:
    """The keys a built-in skill's card fills itself (its token, its code), which a prerequisite list leaves out."""
    card = declared_card(name)
    return (card["token_key"], card["code"]["key"]) if card else ()


# -- the token check ---------------------------------------------------------------------------------------------

_MODULES: Dict[Tuple[str, float], Any] = {}


def card_root(card: Dict[str, Any]) -> pathlib.Path:
    from ouroboros.skill_builtin import bundled_skills_dir

    return bundled_skills_dir() / card["skill"]


def _declared_function(card: Dict[str, Any], which: str = "identity") -> Callable[..., Any]:
    """A function the card declares (``identity`` or ``api_base``), loaded from its file inside the built-in skill (a
    link out of it is refused)."""
    root = card_root(card).resolve()
    path = pathlib.Path(card[which][0]).resolve()
    if not path.is_file() or not path.is_relative_to(root):
        raise LookupError(f"the declared {which} function is not a file inside the skill")
    key = (str(path), path.stat().st_mtime)
    with _lock:
        module = _MODULES.get(key)
        if module is None:
            spec = importlib.util.spec_from_file_location(f"_connection_card_{card['skill']}", path)
            if spec is None or spec.loader is None:
                raise LookupError("the declared identity module cannot be loaded")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _MODULES[key] = module
    return getattr(module, card[which][1])


def check_identity(card: Dict[str, Any], token: str, state_dir: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """``{"ok": True, "username"}`` or ``{"ok": False, "cause": "refused" | "unreachable"}`` as the skill's declared
    function answers; raises on anything else (the caller answers that the check failed, naming nothing). A card that
    declares ``api_base`` names the server first, from the skill's state directory, and the check asks that one: a
    reader that fails asks nobody."""
    identity = _declared_function(card)
    base = (_declared_function(card, "api_base")(state_dir),) if card.get("api_base") else ()
    answer = identity(token, *base, timeout=_IDENTITY_TIMEOUT)
    if isinstance(answer, dict) and answer.get("ok") is True and _ACCOUNT.fullmatch(str(answer.get("username") or "")):
        return {"ok": True, "username": str(answer["username"])}
    if isinstance(answer, dict) and answer.get("ok") is False and answer.get("cause") in ("refused", "unreachable"):
        return {"ok": False, "cause": answer["cause"]}
    raise ValueError("the declared identity function gave an answer of no known shape")


async def api_connection_identity(request: Any) -> Any:
    """``POST /api/onboarding/connection/identity`` ``{skill, token}``: which account a token names, from the declared
    function of a built-in skill. Its errors never carry the token or the address the function called."""
    from starlette.responses import JSONResponse

    from ouroboros.gateway._helpers import request_drive_root, request_json_or
    from ouroboros.skill_loader import skill_state_dir_path

    body = await request_json_or(request, None)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "the body must be a JSON object"}, status_code=400)
    card = declared_card(body.get("skill"))
    if card is None:
        return JSONResponse({"ok": False, "error": "no built-in skill declares a connection card by that name"},
                            status_code=404)
    token = body.get("token")
    if not _token_shaped(token):  # this host's refusal, never the service's («refused» is the service's own answer)
        return JSONResponse({"ok": False, "error": f"a token is 1 to {_TOKEN_MAX} characters with no spaces inside"},
                            status_code=400)
    state_dir = skill_state_dir_path(request_drive_root(request), card["skill"])  # read, never made, by the reader
    try:
        answer = await asyncio.wait_for(asyncio.to_thread(check_identity, card, token.strip(), state_dir),
                                        _IDENTITY_WAIT)
    except asyncio.TimeoutError:
        # The host's deadline says only that the check did not finish: it has no evidence that a request reached the
        # service, so this is never «unreachable» (that is the declared function's own answer, passed through above).
        return JSONResponse({"ok": False, "error": "the identity check did not finish in time"}, status_code=503)
    except Exception:  # noqa: BLE001 — logged without the token or its exception text
        log.warning("The connection card's identity check of %s failed", card["skill"])
        return JSONResponse({"ok": False, "error": "the identity check failed"}, status_code=500)
    return JSONResponse(answer)


def _token_shaped(token: Any) -> bool:
    """Whether ``token`` could be a token at all: 1 to ``_TOKEN_MAX`` characters with no space or line break inside."""
    return (isinstance(token, str) and bool(token.strip()) and len(token) <= _TOKEN_MAX
            and not any(c.isspace() for c in token.strip()))


# -- the completion ----------------------------------------------------------------------------------------------

def parse_connections(raw: Any) -> List[Tuple[Dict[str, Any], str, str, Dict[str, str]]]:
    """The completion's ``connections`` ({skill: {fields: {token field: token}, code, options: {key: value}}}) as
    (card, token, code, options), each skill a built-in one that declares a card; raises ValueError on anything else
    so the completion saves nothing. No message names a value. The code and the options come together or not at all:
    a card whose QR was never drawn sends its token alone (code "")."""
    if raw in (None, {}):
        return []
    if not isinstance(raw, dict) or len(raw) > 4:
        raise ValueError("connections must map built-in skill names to their card's values.")
    parsed = []
    for name, value in raw.items():
        card = declared_card(name)
        if card is None:
            raise ValueError(f"no built-in skill named {str(name)[:64]!r} declares a connection card.")
        fields = value.get("fields") if isinstance(value, dict) else None
        options = value.get("options", {}) if isinstance(value, dict) else None
        code = value.get("code") if isinstance(value, dict) else None
        if not isinstance(fields, dict) or set(fields) != {card["token"]} or not isinstance(options, dict):
            raise ValueError(f"connections.{card['skill']} must carry exactly its {card['token']}.")
        token = fields[card["token"]]
        if not _token_shaped(token):
            raise ValueError(f"connections.{card['skill']}.{card['token']} must be a token.")
        if code is not None and (not isinstance(code, str) or not _CODE.fullmatch(code)):
            raise ValueError(f"connections.{card['skill']}.code must be a minted pairing code (22-64 letters, digits, _ or -).")
        if code is None and options:
            raise ValueError(f"connections.{card['skill']}.options come only with its pairing code.")
        declared = {option["key"]: option for option in card["options"]}
        if any(key not in declared or value not in (declared[key]["on"], declared[key]["off"])
               for key, value in options.items()):
            raise ValueError(f"connections.{card['skill']}.options names only its declared options and their values.")
        parsed.append((card, token.strip(), code or "", {str(key): str(value) for key, value in options.items()}))
    return parsed


def completion_settings(body: Dict[str, Any]) -> Dict[str, str]:
    """What a completion's connection cards add to its one settings write: each card's token, under the key its skill
    declares. The code and the options are the skill's own settings (``settle`` posts them), never the core's."""
    return {card["token_key"]: token for card, token, _code, _options in parse_connections(body.get("connections"))}


def guard_completion(endpoint: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """The completion route with its connection cards: their values are refused from the Telegram Mini App before
    anything is written (a pairing code names the account's owner, the power the skill's own settings refuse there:
    ``request_may_change_owner``). The completion's own write notes the owner's consent (``FinishConsent``)."""
    async def completion(request: Any) -> Any:
        from ouroboros.gateway._helpers import request_json_or

        body = await request_json_or(request, {})
        cards = body.get("connections") if isinstance(body, dict) else None
        if cards and str(request.headers.get(MINIAPP_HEADER, "")).strip():
            from ouroboros.gateway.owner_settings import unsaved_error

            return unsaved_error("A connection card's token and code are not accepted from the Telegram Mini App; "
                                 "finish setup in Ouroboros itself.", 403, code="connection_owner_only")
        return await endpoint(request)
    return completion


class ConsentNotRecorded(RuntimeError):
    """A shown code's consent could not be noted inside its Finish's write: nothing is saved."""


class FinishConsent:
    """A Finish's connection cards in its one settings write (``gateway.onboarding._persist``): the consent and its
    withdrawal run under that writer's document lock, so no other Finish of this profile comes between them and the
    write. A Reset ``selection`` stages them under its receipt; without one they replace the same skills' cards."""

    def __init__(self, drive_root: pathlib.Path, selection: Optional[Dict[str, Any]], raw: Any,
                 written: Dict[str, Any]) -> None:
        from ouroboros.settings_setup_contract import ONBOARDING_ATTEMPT_KEY, ONBOARDING_COMPLETED_KEY

        self.drive_root, self.selection, self.raw, self.recorded, self.superseded = drive_root, selection, raw, [], []
        self.facts = {key: str(written.get(key) or "") for key in (ONBOARDING_COMPLETED_KEY, ONBOARDING_ATTEMPT_KEY)}

    def record(self) -> None:
        """In the write's precondition, before its bytes land: a skill started by it already sees its link."""
        from ouroboros.gateway.owner_settings import SettingsPreconditionFailed

        try:
            self.recorded, self.superseded = _record_consent(self.drive_root, self.raw, selection=self.selection)
        except SettingsPreconditionFailed:
            raise  # the Reset changed: refused as any precondition
        except Exception as exc:  # noqa: BLE001 — a shown code's consent is not on record: its token is not saved
            log.warning("The setup's connection card consent could not be recorded (%s)", type(exc).__name__)
            raise ConsentNotRecorded() from exc

    def unsaved(self) -> None:
        """No commit reported, in the same lock. A Reset draft goes where the document does not name its receipt; an
        ordinary consent goes (``_withdraw``) where the document, read strictly, lacks this write's completion facts.
        An unread document or a write that landed before it failed keeps either: an unknown outcome is no refusal."""
        from ouroboros.config import load_settings_lock_held

        if self.selection:
            return withdraw_reset_draft(self.drive_root, self.selection)
        try:
            settings = load_settings_lock_held(strict=True, persist_upgrades=False) if self.recorded else {}
        except Exception as exc:  # noqa: BLE001
            log.warning("The setup's unsaved connection card consent could not be judged (%s)", type(exc).__name__)
            return
        if self.recorded and any(str(settings.get(key) or "") != value for key, value in self.facts.items()):
            _withdraw(self.drive_root, self.recorded, self.superseded)

    def saved(self) -> None:
        """After the commit: a Reset draft is activated by the receipt it committed, inside the write's lock; an
        ordinary consent settles once that lock is free (a starter run still installing settles after it)."""
        from ouroboros.skill_starter import update_marker

        if self.selection:
            update_marker(self.drive_root, lambda marker: committed_reset_cards(marker, self.selection), fsync=True)
        elif self.recorded:
            settle_later(self.drive_root)


def _withdraw(drive_root: pathlib.Path, recorded: List[Dict[str, Any]], superseded: List[Dict[str, Any]]) -> None:
    """Take back exactly this completion's records under the marker's lock, putting back in their place exactly the
    cards its own write replaced as it read them (``_record_consent``). A record is this completion's only while it
    stands exactly as written (``_replace_card``): an outcome another writer recorded since (a settle, an uninstall)
    and a newer choice stay. Every other key and record stays; cards that cannot be read are not written over."""
    from ouroboros.skill_starter import update_marker

    def change(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        standing = current.get("connections", [])
        if current.get("reset_id") or not isinstance(standing, list):
            return None  # the original non-Reset consent is gone, or nothing of it can be read now
        restored: List[Any] = []
        for card in standing:
            if card in recorded:  # as this completion wrote it, never merely the same skill and moment
                restored += [old for old in superseded if old["skill"] == card["skill"]]
            else:
                restored.append(card)
        return {"connections": restored} if restored != standing else None

    try:
        update_marker(drive_root, change)
    except Exception as exc:  # noqa: BLE001
        log.warning("The setup's unsaved connection card consent could not be withdrawn (%s)", type(exc).__name__)


UNVERIFIED_LINK = "unverified"  # no code's SHA-256 is this: a link may wait that cannot be read, so nobody binds yet


def _code_digest(code: Any) -> Optional[str]:
    """The SHA-256 of a code in the form the wizard mints, else None: what a card showed cannot be named."""
    import hashlib

    return hashlib.sha256(code.encode("utf-8")).hexdigest() if isinstance(code, str) and _CODE.fullmatch(code) else None


_TO_POST = ("pending", "waiting")  # the writer's only states of a card whose post is still to come


def _settled(record: Dict[str, Any]) -> bool:
    """Whether a card's ``post`` is an outcome its writer records: ``posted``, ``none`` (its token went alone) or
    ``failed: …``. A status nobody wrote (missing, of another type, any other word) is no outcome."""
    post = record.get("post")
    return post in ("posted", "none") or (isinstance(post, str) and post.startswith("failed:"))


def _no_link(record: Dict[str, Any]) -> bool:
    """Whether a card says positively that no link the wizard showed stands behind it: it holds no code and keeps no
    digest, and it either sent its token alone and is still to settle (``pending`` with empty ``options``, the shape
    its writer records) or has a settled outcome (posted; none; failed, where an owner's uninstall, or a release that
    kept no digest, dropped what it held). Any other card may stand for one, its link unknown: one still to settle
    that lost its code, or one under a status nobody wrote. The link's reader, the settle and the retirements read a
    card by this one rule."""
    if "code" in record or "pairing_digest" in record:
        return False
    return _settled(record) or (record.get("post") == "pending" and record.get("options") == {})


def _this_attempt(record: Dict[str, Any], marker: Dict[str, Any]) -> Optional[bool]:
    """Whether a card belongs to the attempt the marker is under: False only for another Reset's (two ids that
    differ), None where that cannot be told (an id of another type, or on one side alone). An ordinary setup has none
    on either side; older records spell that ``null``."""
    ids = ["" if value is None else value for value in (record.get("reset_id"), marker.get("reset_id"))]
    if not all(isinstance(value, str) for value in ids) or bool(ids[0]) != bool(ids[1]):
        return None
    return ids[0] == ids[1]


def _named(record: Any) -> bool:
    """Whether a card names its skill as a declaration does (``_NAME``): only such a card is another skill's."""
    return isinstance(record, dict) and isinstance(record.get("skill"), str) and bool(_NAME.fullmatch(record["skill"]))


def _staged(pending: Any) -> Optional[List[Dict[str, Any]]]:
    """A Reset draft's cards as their writer stages them, one or more and each ``_named``, else None (unknown)."""
    records = pending.get("records") if isinstance(pending, dict) else None
    return records if isinstance(records, list) and records and all(_named(record) for record in records) else None


def _draft_may_hold(marker: Dict[str, Any], skill: str) -> bool:
    """Whether a Reset Finish staged a card that may hold a code shown for ``skill`` and its outcome is not known yet:
    until it is activated or positively cancelled the code grants nothing and no link is said not to wait."""
    pending = marker.get("pending_connections")
    records = _staged(pending)
    if records is None:
        return pending is not None  # a draft nobody can read, or no writer stages, may hold any skill's link
    return any(record["skill"] == skill and not _no_link(record) and _this_attempt(record, marker) is not False
               for record in records)


def awaited_code_digest(drive_root: Any, skill: str) -> Optional[str]:
    """The SHA-256 of the one-time code the wizard showed for ``skill``, else None: while the card still holds the code
    (its post pending or waiting, whatever its installation's standing, which may still be landing or unreadable),
    and after a card that held one was retired unposted (its ``pairing_digest``, until an owner uninstall drops it).
    The skill's own rule for a link it waits for applies from its first moment; only a post that landed hands the code
    to the skill itself. None means no link waits: no marker at all (a server, Docker or an older install) or no card
    of this Reset for ``skill`` but those that positively hold none (``_no_link``). A marker or card that exists but
    cannot be read or verified (a card still to settle that lost its code, or under a status nobody wrote, included),
    and a Reset Finish's staged card until its outcome is known, name ``UNVERIFIED_LINK``: the skill then binds nobody
    new. Never raises; the code itself never leaves the record."""
    from ouroboros.skill_starter import strict_marker

    marker = strict_marker(drive_root)
    if marker is None:
        return UNVERIFIED_LINK
    records = marker.get("connections", [])
    if not isinstance(records, list) or _draft_may_hold(marker, skill):  # a falsy other type too: never "no card"
        return UNVERIFIED_LINK
    for record in records:
        if not _named(record):
            return UNVERIFIED_LINK  # a card nobody can read, or whose skill no declaration names, may be this skill's
        if record["skill"] != skill or _no_link(record):
            continue
        this = _this_attempt(record, marker)
        if this is False:
            continue
        if this is None:
            return UNVERIFIED_LINK  # it may be the link this attempt showed
        if "pairing_digest" in record:  # a card retired unposted: the link it showed stays required
            held = record["pairing_digest"]
            return held if isinstance(held, str) and _DIGEST.fullmatch(held) else UNVERIFIED_LINK
        # Only a pending or waiting post still holds its code: one without it, or anything else, is not as written.
        waits = record.get("post") in _TO_POST
        return _code_digest(record.get("code")) or UNVERIFIED_LINK if waits else UNVERIFIED_LINK
    return None


# -- after the write: the owner's consent and the one post ----------------------------------------------------------

def selected_reset_cards(drive_root: pathlib.Path, raw: Dict[str, Any], ids: Optional[List[str]],
                         settings: Dict[str, Any]) -> bool:
    """Match card names to the selected built-in source items, including a default list."""
    from ouroboros.skill_sources import load_sources
    from ouroboros.skill_starter import starter_ids

    sources = [row for row in load_sources(settings) if row["kind"] == "builtin"]
    selected = set(ids if ids is not None else starter_ids(drive_root, settings, sources))
    return all(any(f"{source['id']}/{name}" in selected for source in sources) for name in raw)


def committed_reset_cards(marker: Dict[str, Any], selection: Dict[str, Any]) -> Dict[str, Any]:
    """Activate the cards staged by this committed Finish; recovery runs the same comparison after a stop."""
    pending = marker.get("pending_connections")
    if pending is None or marker.get("reset_id") != selection.get("reset_id"):
        return {}
    committed, receipt = selection.get("connection_receipt"), _draft_receipt(pending)
    if not receipt or not (committed is None or (isinstance(committed, str) and committed)):
        return {}  # the draft cannot be told from the committed one: it stays unknown
    if receipt != committed:
        return {"pending_connections": None}  # this Finish won without that draft's cards
    records = _staged(pending)  # cards its reader cannot read stay unknown under their own receipt too
    return {} if records is None else {"connections": records, "pending_connections": None}


def _draft_receipt(pending: Any) -> str:
    receipt = pending.get("receipt") if isinstance(pending, dict) else None
    return receipt if isinstance(receipt, str) else ""


def uncommitted_reset_draft(marker: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """The field that cancels a staged draft whose Finish positively did not commit: ``settings``, the document read
    strictly under its writer, holds no selection or one that names another receipt or none. ``{}`` while that cannot
    be said: a draft without its own receipt, or a selection nobody can read."""
    from ouroboros.skill_starter import RESET_SELECTION_SETTING

    receipt, raw = _draft_receipt(marker.get("pending_connections")), settings.get(RESET_SELECTION_SETTING)
    try:
        selection = json.loads(raw) if raw not in (None, "") else {}
    except (TypeError, ValueError):
        return {}
    if not receipt or not isinstance(selection, dict):
        return {}
    named = selection.get("connection_receipt")
    other = named is None or (isinstance(named, str) and named != "" and named != receipt)
    return {"pending_connections": None} if other else {}


def withdraw_reset_draft(drive_root: pathlib.Path, selection: Dict[str, Any]) -> None:
    """After a Reset Finish whose settings write reported no commit, in that writer's lock: drop exactly its own staged
    cards where the document, read strictly, does not name their receipt. An unread document, or a write that landed
    before it failed, keeps them for the next start to settle. Never raises: the write's own refusal is the answer."""
    try:
        _cancel_unsaved(drive_root, selection["connection_receipt"])
    except Exception as exc:  # noqa: BLE001 — the draft stays unknown
        log.warning("The setup's unsaved Reset card could not be withdrawn (%s)", type(exc).__name__)


def cancel_unsaved_draft(drive_root: pathlib.Path) -> None:
    """Drop a staged draft no saved Finish names, under the settings writer, so no Finish is between the two. Never
    raises: a writer or a document that cannot be read leaves it unknown."""
    from ouroboros.gateway.owner_settings import settings_document_mutation

    try:
        with settings_document_mutation():
            _cancel_unsaved(drive_root)
    except Exception as exc:  # noqa: BLE001
        log.warning("The setup's staged Reset card could not be judged (%s)", type(exc).__name__)


def _cancel_unsaved(drive_root: pathlib.Path, receipt: str = "") -> None:
    from ouroboros.config import load_settings_lock_held
    from ouroboros.skill_starter import update_marker

    settings = load_settings_lock_held(strict=True, persist_upgrades=False)
    update_marker(drive_root, lambda marker: uncommitted_reset_draft(marker, settings) if not receipt or
                  _draft_receipt(marker.get("pending_connections")) == receipt else {}, fsync=True)


def record_consent(drive_root: pathlib.Path, raw: Any, *, selection: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Save consent for this root and Reset. Tokens stay in Settings and never enter the marker. Raises where a card
    that showed a code, or any card of a Reset, could not be recorded; a token sent alone needs no record."""
    return _record_consent(drive_root, raw, selection=selection)[0]


def _record_consent(drive_root: pathlib.Path, raw: Any, *, selection: Optional[Dict[str, Any]] = None
                    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``record_consent`` and, for an ordinary setup, the cards its write replaced, taken from the very read that write
    made under the marker's lock: what a refused completion puts back (``_withdraw``). Cards that cannot be read fail
    that write, so they never stand for "none replaced"."""
    from ouroboros.skill_starter import update_marker

    reset_id = selection["reset_id"] if selection else ""
    records: List[Dict[str, Any]] = []
    superseded: List[Dict[str, Any]] = []
    try:
        records = [{"skill": card["skill"], "token_key": card["token_key"], **({"code": code} if code else {}),
                    **({"reset_id": reset_id} if reset_id else {}), "release": _bundled_release(card),
                    "options": options, "at": utc_now_iso(), "post": "pending"}
                   for card, _token, code, options in parse_connections(raw)]
        if records:
            names = {record["skill"] for record in records}

            def add(marker: Dict[str, Any]) -> Dict[str, Any]:
                if (marker.get("reset_id") or "") != reset_id:
                    from ouroboros.gateway.owner_settings import SettingsPreconditionFailed
                    raise SettingsPreconditionFailed("The connection card's Reset has changed.")
                if selection:
                    return {"pending_connections": {"receipt": selection["connection_receipt"], "records": records}}
                standing = marker.get("connections", [])
                if not isinstance(standing, list):
                    raise ValueError("the recorded connection cards cannot be read")
                replaced = [isinstance(old, dict) and isinstance(old.get("skill"), str) and old["skill"] in names
                            for old in standing]
                superseded[:] = [old for old, gone in zip(standing, replaced) if gone]
                return {"connections": [old for old, gone in zip(standing, replaced) if not gone] + records}

            update_marker(drive_root, add, fsync=bool(selection))
        return records, superseded
    except Exception as exc:  # noqa: BLE001
        if reset_id or any("code" in record for record in records):
            raise  # no receipt, and no token, is saved before the cards whose code was shown are on record
        log.warning("The setup's connection card consent could not be recorded (%s)", type(exc).__name__)
        return [], []


def _bundled_release(card: Dict[str, Any]) -> str:
    """The release digest of the app's bundled skill the card belongs to: what the owner connected at Finish."""
    from ouroboros.skill_builtin import bundled_release_digest

    try:
        return bundled_release_digest(card_root(card))
    except Exception:  # noqa: BLE001 — an unreadable bundle names no release: nothing is granted or posted
        return ""


_TERMINAL = ("skipped", "failed")


def _installed_copy(drive_root: pathlib.Path, name: str) -> Any:
    """The loaded skill of that name in the built-in bucket, or None (another skill that took the name elsewhere,
    e.g. one a person added, never receives the card's consent)."""
    from ouroboros.config import get_skills_repo_path
    from ouroboros.skill_loader import find_skill

    skill = find_skill(drive_root, name, repo_path=get_skills_repo_path() or None)
    if skill is None or getattr(skill, "load_error", "") or getattr(skill, "location", "") != "native":
        return None
    return skill


def _installation(drive_root: pathlib.Path, record: Dict[str, Any],
                  marker: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
    """Whether the consent's own installation stands, read again before each effect, and which one it is: ("",
    chosen) when the built-in bucket holds the skill installed from the built-in source (as this Reset's landing where
    the consent belongs to one) with exactly the release the consent recorded, unchanged, and the installation a
    settle bound to the card (``allow_installation``: the folder's identity and its landing; ``chosen`` names release,
    token and folder); ("wait", {}) while that installation has not landed; otherwise why it never will (the card is
    retired and its code dropped). A consent that recorded no release names none: it is retired, never matched to
    whatever is installed now."""
    from ouroboros.skill_grant_follow import allow_installation
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.skill_sources import BUILTIN_ID

    name = str(record.get("skill") or "")
    outcome = (marker.get("results") or {}).get(f"{BUILTIN_ID}/{name}") or {}
    if outcome.get("status") in _TERMINAL:
        return f"failed: the skill was not installed ({str(outcome.get('code') or outcome['status'])[:80]})", {}
    release = str(record.get("release") or "")
    if not release:
        return "failed: the release the owner connected was not recorded", {}
    landing = read_install_record(drive_root, name) or {}
    if (landing.get("source") or {}).get("kind") != "builtin" or (
            record.get("reset_id") and landing.get("starter_reset_id") != record["reset_id"]):
        return "wait", {}
    skill = _installed_copy(drive_root, name)
    if skill is None:
        return "wait", {}
    if (landing.get("release") or {}).get("digest") != release or getattr(skill, "content_hash", "") != release:
        return "failed: the installed copy is not the release the owner connected", {}
    token = allow_installation(drive_root, skill)
    if not token:
        return "wait", {}
    if record.get("installation") and record["installation"] != token:
        return "failed: the installation the owner connected was replaced", {}
    return "", {"skill": name, "release": release, "installation": token,
                "skill_dir": str(pathlib.Path(skill.skill_dir).resolve())}


def _turn_on(drive_root: pathlib.Path, name: str, since: str, chosen: Dict[str, str]) -> str:
    """Where the install grants reviewed skills on its own, the owner's consent turns on an installed skill that is not
    yet granted and on: the lifecycle's grant of every key and permission it asks, enable after grant (the install's
    own policy, applied to the consent given at Finish), or its enable when it asks for nothing to grant. "" when
    nothing was done: the skill is already granted and on, or the install grants nothing on its own (the owner allows
    the skill in Extensions); else what happened. An Off recorded after the consent (``since``, the card's ``at``) is
    the owner's newer choice: a later start never turns the skill on over it. The lifecycle job itself checks that
    (``_keep_off_since``) and the automatic-grant setting again (``_while_auto_grant``), so an Off, or automatic grants
    turned off, that lands while the job waits in the lane still stands, its grants unchanged;
    so does the ``chosen`` installation (``_expected_installation``): a job finding another skill there does nothing
    and answers "wait", the next event reading the installation again."""
    from ouroboros.config import REPO_DIR, get_auto_grant_enabled, get_skills_repo_path
    from ouroboros.skill_loader import find_skill, grant_status_for_skill, load_enabled

    if not get_auto_grant_enabled():
        return ""
    skill = find_skill(drive_root, name, repo_path=get_skills_repo_path() or None)
    if skill is None or getattr(skill, "load_error", ""):
        return ""
    status = grant_status_for_skill(drive_root, skill)
    if status["all_granted"] and load_enabled(drive_root, name):
        return ""
    from ouroboros.skill_lifecycle_actions import off_chosen_since, run_skill_action

    if off_chosen_since(drive_root, name, since):  # already decided: no job to queue
        return ""
    from ouroboros.gateway.extensions import _ApiReviewCtx

    ctx = _ApiReviewCtx(pathlib.Path(drive_root), pathlib.Path(REPO_DIR))
    ctx.task_id = ""
    ctx._skill_owner_client_host = "setup"  # the owner's consent was given at the setup's Finish
    items = [*status["requested_keys"], *status["requested_permissions"]]
    result = run_skill_action(ctx, name, "grant" if items else "enable", items=items or None,
                              repo_path=get_skills_repo_path(), _owner_actor="owner_ui", _enable_after_grant=bool(items),
                              _keep_off_since=since, _expected_installation=chosen, _while_auto_grant=True)
    if result.get("code") in ("owner_choice", "auto_grant_off"):
        return ""  # an Off, or automatic grants off, landed while the job waited: nothing was granted or switched
    if result.get("code") == "installation_changed":
        return "wait"  # another installation stood there inside the lane: nothing was granted or switched
    if not result.get("ok"):
        return f"failed: {str(result.get('error') or 'refused')[:200]}"
    return "granted" if result.get("enabled") else f"granted, not on: {str(result.get('setup_error') or '')[:200]}"


def _server_port() -> int:
    import os

    from ouroboros.config import AGENT_SERVER_PORT, resolve_port_file

    try:
        port = int(resolve_port_file().read_text(encoding="utf-8").strip())
        if port > 0:
            return port
    except (OSError, ValueError):
        pass
    return int(os.environ.get("OUROBOROS_SERVER_PORT") or AGENT_SERVER_PORT)


def _bodies(card: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Every skill-settings value of the card by the route it declares: the code and the chosen options together
    (none for a card that sent its token alone)."""
    bodies: Dict[str, Dict[str, str]] = {card["code"]["route"]: {card["code"]["key"]: str(record["code"])}} \
        if record.get("code") else {}
    for option in card["options"]:
        if option["key"] in record.get("options", {}):
            bodies.setdefault(option["route"], {})[option["key"]] = record["options"][option["key"]]
    return bodies


Answer = Tuple[int, Dict[str, Any]]  # a route's HTTP status and its JSON object ({} when it sent none)


Send = Callable[[str, Dict[str, str], Dict[str, str]], Answer]  # (path, body, the chosen installation)


def _post(record: Dict[str, Any], chosen: Dict[str, str], *, post: Optional[Send] = None) -> str:
    """ONE post per declared route of the card's skill-settings values, each to the ``chosen`` installation alone
    (``_loopback_post``): «posted», «none» (the card sent its token alone: nothing to post), «waiting» (the route,
    or that installation's publication, does not serve yet: the next event tries again), or «failed: …» (the route
    refused it, or answered that it left the owner's values unchanged: ``owner_ignored``, which saved nothing of
    them)."""
    card = declared_card(record["skill"])
    if card is None:
        return "failed: the skill no longer declares its card"
    send = post or _loopback_post
    bodies = _bodies(card, record)
    if not bodies:
        return "none"
    for route, body in bodies.items():
        status, answer = send(f"/api/extensions/{card['skill']}/{route}", body, chosen)
        if status in _NOT_LIVE:
            return "waiting"
        if not 200 <= status < 300:
            return f"failed: the route answered {status}"
        if answer.get("owner_ignored") is True:
            return "failed: the route left the owner's values unchanged (owner_ignored)"
    return "posted"


def _resolved(path: str) -> str:
    try:
        return str(pathlib.Path(path).resolve()) if path else ""
    except (OSError, ValueError):
        return ""


def _loopback_post(path: str, body: Dict[str, str], chosen: Dict[str, str]) -> Answer:
    """This server's own request to a skill route: from 127.0.0.1, with no Origin and no Mini App mark, so the route's
    guard reads the owner's local session. Nothing reaches this but ``settle``, from a consent the owner gave at a
    Finish the Mini App could not send; no route lets a caller choose what it posts. It is sent only while the live
    publication of the card's skill was loaded from the ``chosen`` installation (its token, bound to the generation at
    load) and that installation's folder at its release, and names that publication's generation, which the dispatcher
    matches against the route it calls (``EXPECTED_GENERATION_HEADER``): another publication answers 409, as a route
    not serving yet. Call it off the event loop."""
    from ouroboros.extension_registry_state import EXPECTED_GENERATION_HEADER, live_publication

    live = live_publication(chosen.get("skill", ""))
    if (not live or live["content_hash"] != chosen.get("release") or not chosen.get("installation")
            or live.get("installation") != chosen["installation"]
            or _resolved(live["skill_dir"]) != chosen.get("skill_dir")):
        return 0, {}  # that installation is not the one serving (yet): the next event tries again
    request = urllib.request.Request(f"http://127.0.0.1:{_server_port()}{path}", data=json.dumps(body).encode("utf-8"),
                                     method="POST", headers={"Content-Type": "application/json",
                                                             EXPECTED_GENERATION_HEADER: live["generation"]})
    try:
        with open_url(request, timeout=30) as answer:
            status, raw = int(answer.status), answer.read(65536)
    except urllib.error.HTTPError as answer:
        return int(answer.code), {}
    except Exception:  # noqa: BLE001 — not answering yet
        return 0, {}
    try:
        payload = json.loads(raw.decode("utf-8"))
    except ValueError:
        payload = {}
    return status, payload if isinstance(payload, dict) else {}


def settle(drive_root: pathlib.Path, *, post: Optional[Send] = None) -> List[Dict[str, Any]]:
    """For each recorded card whose skill is installed: its turn-on where the install grants on its own
    (``_turn_on``), then its one post. The outcomes land in the marker and the code leaves it once posted or refused;
    a skill not installed yet, or a route not serving yet (a skill the owner has still to allow among them), waits for
    the next event. Never raises; call it off the server's event loop."""
    try:
        with _SETTLE:
            return _settle_records(drive_root, post=post)
    except Exception as exc:  # noqa: BLE001
        log.warning("The setup's connection cards could not be settled (%s)", type(exc).__name__)
        return []


def _replace_card(drive_root: pathlib.Path, previous: dict, replacement: dict) -> bool:
    """A late result belongs to this exact consent and Reset. Preserve concurrent writes to the marker."""
    from ouroboros.skill_starter import update_marker

    def change(marker: dict) -> Optional[dict]:
        records = marker.get("connections") or []
        if _this_attempt(previous, marker) is not True or previous not in records:
            return None
        return {"connections": [replacement if entry == previous else entry for entry in records]}

    marker = update_marker(drive_root, change)
    return _this_attempt(replacement, marker) is True and replacement in (marker.get("connections") or [])


def _retired(record: Dict[str, Any], standing: str) -> Dict[str, Any]:
    """A card that will never post (another release or installation, a starter item that ended skipped or failed, a
    route that refused it): its code leaves the record but keeps its digest, so the private link the owner was shown at
    Finish stays the only one the skill binds until a binding spends it (Telegram: ``TELEGRAM_PAIRING_SPENT``) or an
    owner uninstall retires the card (``retire_uninstalled_cards``). A code that names no digest, as a card still to
    settle that lost its code, leaves ``null`` there: the link stays unknown, never "none was shown"; a digest the card
    already kept stands, and a card that sent its token alone keeps none (``_no_link``)."""
    retired = {key: value for key, value in record.items() if key != "code"}
    if "pairing_digest" not in record and not _no_link(record):
        retired["pairing_digest"] = _code_digest(record.get("code"))
    return {**retired, "post": standing}


def retire_uninstalled_cards(marker: Dict[str, Any], name: str, removed: Optional[Dict[str, Any]],
                             withdrawn: Optional[Dict[str, Any]] = None, *, bucket: str) -> Dict[str, Any]:
    """The marker's fields a confirmed owner uninstall of folder ``name`` changes, ``{}`` for none. Only a removal that
    proves the built-in copy gone changes any: its folder's ``bucket`` is the built-in one and the install record just
    cleared (``removed``), where there was one, names the built-in ``name``. A card of exactly this attempt then loses
    its pairing code and digest where it was bound to that copy, keeps only a digest (its own installation ended), was
    that record's landing, or had its choice withdrawn under this Reset (``withdrawn``: it never lands). A staged Reset
    card (``pending_connections``) likewise. A name alone, a card of an unknown attempt and one still to land wait."""
    from ouroboros.skill_sources import BUILTIN_ID

    landing = removed or {}
    native = landing == {"native_target": name}  # this built-in folder itself, proven gone without any record
    if bucket != "native" or (landing and not native and ((landing.get("source") or {}).get("kind") != "builtin"
                                                          or (landing.get("entry") or name) != name)):
        return {}
    fact = (withdrawn or {}).get(f"{BUILTIN_ID}/{name}")
    never = isinstance(fact, dict) and bool(fact.get("reset_id")) and fact.get("reset_id") == marker.get("reset_id") \
        and fact.get("name") == name and not fact.get("unproven")

    def retire(record: Any) -> Any:
        if not isinstance(record, dict) or record.get("skill") != name or _this_attempt(record, marker) is not True:
            return record
        waits = not _settled(record)  # its post still owed, or a status nobody wrote: it ends as an uninstall
        landed = bool(landing) and (landing.get("starter_reset_id") or "") == (record.get("reset_id") or "")
        if not (waits or "code" in record or "pairing_digest" in record) or not (
                record.get("installation") or "pairing_digest" in record or landed or never):
            return record
        kept = {key: value for key, value in record.items() if key not in ("code", "pairing_digest")}
        return {**kept, "post": "failed: the owner uninstalled the skill"} if waits else kept

    fields: Dict[str, Any] = {}
    cards, pending = marker.get("connections"), marker.get("pending_connections")
    if isinstance(cards, list) and (kept := [retire(card) for card in cards]) != cards:
        fields["connections"] = kept
    staged = pending.get("records") if isinstance(pending, dict) else None
    if isinstance(staged, list) and (kept := [retire(card) for card in staged]) != staged:
        fields["pending_connections"] = {**pending, "records": kept}
    return fields


def retire_marked_uninstalls(drive_root: pathlib.Path) -> None:
    """At a start: a confirmed uninstall whose own note of the cards was cut short (``after_owner_uninstall``) is taken
    from its durable mark (``builtin_uninstalled_at``), where every card of that skill that may stand for a link (one
    ``_no_link`` does not clear, a code-holding one or one still to settle that lost its code alike) was consented to
    before it. Never raises: a link it cannot judge stays required."""
    from ouroboros.skill_starter import update_marker
    from ouroboros.skill_uninstall_state import builtin_uninstalled_at

    def change(marker: Dict[str, Any]) -> Dict[str, Any]:
        reset_id, pending, fields = marker.get("reset_id"), marker.get("pending_connections"), {}
        lists = [marker.get("connections"), pending.get("records") if isinstance(pending, dict) else None]
        held = [card for cards in lists if isinstance(cards, list) for card in cards
                if isinstance(card, dict) and not _no_link(card)]
        for name in sorted({card["skill"] for card in held if isinstance(card.get("skill"), str)}):
            at = builtin_uninstalled_at(drive_root, name, reset_id)
            if at and all(card.get("reset_id") == reset_id and datetime.fromisoformat(card["at"]) <= at
                          for card in held if card.get("skill") == name):
                fields.update(retire_uninstalled_cards({**marker, **fields}, name, {  # with that mark it never lands
                    "source": {"kind": "builtin"}, "starter_reset_id": reset_id}, bucket="native"))
        return fields

    try:
        update_marker(drive_root, change, fsync=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("A recorded uninstall's connection cards could not be retired (%s)", type(exc).__name__)


def _settle_records(drive_root: pathlib.Path, *, post: Optional[Send]) -> List[Dict[str, Any]]:
    from ouroboros.skill_starter import read_marker

    marker = read_marker(drive_root)
    for record in marker.get("connections") or []:
        if not _named(record) or record.get("post") not in ("pending", "waiting"):
            continue
        name = str(record.get("skill") or "")
        if _this_attempt(record, marker) is not True:
            continue
        standing, chosen = _installation(drive_root, record, marker)
        if standing == "wait":
            continue
        if not standing and not _no_link(record) and not _code_digest(record.get("code")):
            # A code that cannot be read, or a card still to settle without its code: never granted, posted or read
            # as none (its options are never posted alone).
            standing = "failed: the code the card showed cannot be read"
        if standing:  # terminal: the card is retired and the code it held leaves the record
            _replace_card(drive_root, record, _retired(record, standing))
            continue
        if record.get("installation") != chosen["installation"]:  # the choice is saved before any effect
            bound = {**record, "installation": chosen["installation"]}
            if not _replace_card(drive_root, record, bound):
                continue
            record = bound
        turned = _turn_on(drive_root, name, str(record.get("at") or ""), chosen)
        if turned == "wait":
            continue
        if turned:
            granted = {**record, "grant": turned}
            if not _replace_card(drive_root, record, granted):
                continue
            record = granted
        current = read_marker(drive_root)
        if record not in (current.get("connections") or []):
            continue
        standing, chosen = _installation(drive_root, record, current)  # again, right before the post
        if standing:
            if standing != "wait":
                _replace_card(drive_root, record, _retired(record, standing))
            continue
        posted = _post(record, chosen, post=post)
        result = {**record, "post": posted}
        if posted in ("posted", "none"):
            result.pop("code", None)  # the skill holds it now
        elif posted != "waiting":
            result = _retired(record, posted)  # refused: the link it showed stays required
        _replace_card(drive_root, record, result)
    return read_marker(drive_root).get("connections") or []


def settle_later(drive_root: pathlib.Path) -> None:
    """``settle`` in its own background thread, when the marker holds a card still to post."""
    from ouroboros.skill_starter import read_marker

    if any(isinstance(record, dict) and record.get("post") in ("pending", "waiting")
           for record in read_marker(drive_root).get("connections") or []):
        threading.Thread(target=settle, args=(drive_root,), daemon=True, name="connection-cards").start()


__all__ = [
    "UNVERIFIED_LINK", "api_connection_identity", "awaited_code_digest", "cancel_unsaved_draft", "card_keys",
    "completion_settings", "declared_card", "guard_completion", "parse_connections", "record_consent",
    "retire_marked_uninstalls", "retire_uninstalled_cards", "settle", "settle_later", "starter_connection",
    "uncommitted_reset_draft", "withdraw_reset_draft",
]
