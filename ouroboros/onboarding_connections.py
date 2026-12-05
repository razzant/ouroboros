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
  and notes consent in the starter marker before starting the skill. After Reset only the Finish that commits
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
from typing import Any, Callable, Dict, List, Optional, Tuple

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
    ``request_may_change_owner``), and once a completion that carried them is saved, the owner's consent is recorded
    and the cards settle in the background."""
    async def completion(request: Any) -> Any:
        from ouroboros.gateway._helpers import request_drive_root, request_json_or

        body = await request_json_or(request, {})
        cards = body.get("connections") if isinstance(body, dict) else None
        if cards and str(request.headers.get(MINIAPP_HEADER, "")).strip():
            from ouroboros.gateway.owner_settings import unsaved_error

            return unsaved_error("A connection card's token and code are not accepted from the Telegram Mini App; "
                                 "finish setup in Ouroboros itself.", 403, code="connection_owner_only")
        # The consent is noted BEFORE the write that saves the token: a skill that starts on that write already sees
        # the link it waits for (``awaited_code_digest``). Only a write that positively did not land withdraws it;
        # an unknown outcome (``saved: null``, a write still finishing) keeps it.
        drive_root = request_drive_root(request) if cards else None
        if cards:
            from ouroboros.skill_starter import reset_governs

            if await asyncio.to_thread(reset_governs, drive_root):
                # The settings writer records only its winning Reset cards; a Reset whose offer marker is gone
                # (a durable receipt says it ran) is never mistaken for an ordinary setup here.
                return await endpoint(request)
        before = await asyncio.to_thread(_connections, drive_root) if cards else []
        recorded = await asyncio.to_thread(record_consent, drive_root, cards) if cards else []
        response = await endpoint(request)
        if recorded and _unsaved(response):
            await asyncio.to_thread(_withdraw, drive_root, recorded, before)
        elif recorded:
            settle_later(drive_root)  # an installed skill settles now; a starter run still installing settles after it
        return response
    return completion


def _unsaved(response: Any) -> bool:
    """Whether a completion answer says positively that its write did not land (``saved: false``)."""
    try:
        payload = json.loads(bytes(getattr(response, "body", b"") or b"{}"))
    except ValueError:
        return False
    return isinstance(payload, dict) and payload.get("saved") is False


def _connections(drive_root: pathlib.Path) -> List[Any]:
    """The marker's cards before this completion."""
    from ouroboros.skill_starter import read_marker

    try:
        return list(read_marker(drive_root).get("connections") or [])
    except Exception:  # noqa: BLE001 — unreadable: nothing of it to put back
        return []


def _withdraw(drive_root: pathlib.Path, recorded: List[Dict[str, Any]], before: List[Any]) -> None:
    """Take back exactly this completion's records under the marker's lock, and put back what they replaced; every
    other key and record of the marker (a starter run's, another completion's) stays."""
    from ouroboros.skill_starter import update_marker

    ours = {(record["skill"], record["at"]) for record in recorded}

    def change(current: Dict[str, Any]) -> Dict[str, Any]:
        if current.get("reset_id"):
            return {}  # the original non-Reset consent is gone
        kept = [c for c in current.get("connections") or [] if (c.get("skill"), c.get("at")) not in ours]
        present = {c.get("skill") for c in kept}
        replaced = [c for c in before if isinstance(c, dict) and c.get("skill") in {s for s, _ in ours}
                    and c.get("skill") not in present]
        return {"connections": kept + replaced}

    try:
        update_marker(drive_root, change)
    except Exception as exc:  # noqa: BLE001
        log.warning("The setup's unsaved connection card consent could not be withdrawn (%s)", type(exc).__name__)


def awaited_code_digest(drive_root: Any, skill: str) -> Optional[str]:
    """The SHA-256 of the one-time code the wizard showed for ``skill``, else None: while the card still holds the code
    (its post pending or waiting, whatever its installation's standing, which may still be landing or unreadable),
    and after a card that held one was retired unposted (its ``pairing_digest``, until an owner uninstall drops it).
    The skill's own rule for a link it waits for applies from its first moment; only a post that landed hands the code
    to the skill itself. Never raises; the code itself never leaves the record."""
    import hashlib

    from ouroboros.skill_starter import read_marker

    try:
        marker = read_marker(pathlib.Path(drive_root))
        records = marker.get("connections") or []
    except Exception:  # noqa: BLE001 — unreadable: no promise is known
        return None
    for record in records:
        if not isinstance(record, dict) or record.get("reset_id") != marker.get("reset_id") \
                or record.get("skill") != skill:
            continue
        if isinstance(record.get("pairing_digest"), str) and _DIGEST.fullmatch(record["pairing_digest"]):
            return record["pairing_digest"]  # a card retired unposted: the link it showed stays required
        if record.get("post") in ("pending", "waiting") and isinstance(record.get("code"), str) \
                and _CODE.fullmatch(record["code"]):
            return hashlib.sha256(record["code"].encode("utf-8")).hexdigest()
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
    if not isinstance(pending, dict) or marker.get("reset_id") != selection.get("reset_id"):
        return {}
    if pending.get("receipt") and pending["receipt"] == selection.get("connection_receipt"):
        return {"connections": pending["records"], "pending_connections": None}
    return {"pending_connections": None}  # this Finish won without that draft's cards


def record_consent(drive_root: pathlib.Path, raw: Any, *, selection: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Save consent for this root and Reset. Tokens stay in Settings and never enter the marker."""
    from ouroboros.skill_starter import update_marker

    reset_id = selection["reset_id"] if selection else ""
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
                kept = [old for old in marker.get("connections") or [] if old.get("skill") not in names]
                return {"connections": kept + records}

            update_marker(drive_root, add, fsync=bool(selection))
        return records
    except Exception as exc:  # noqa: BLE001
        if reset_id:
            raise  # a Reset cannot publish its receipt until the matching cards are durable
        log.warning("The setup's connection card consent could not be recorded (%s)", type(exc).__name__)
        return []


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
    load) and that installation's folder at its release, and names
    that publication's generation, which the dispatcher matches against the route it calls
    (``EXPECTED_GENERATION_HEADER``): another publication answers 409, as a route not serving yet. Call it off the
    event loop."""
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
        with urllib.request.urlopen(request, timeout=30) as answer:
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
        if previous.get("reset_id") != marker.get("reset_id") or previous not in records:
            return None
        return {"connections": [replacement if entry == previous else entry for entry in records]}

    marker = update_marker(drive_root, change)
    return replacement.get("reset_id") == marker.get("reset_id") and replacement in (marker.get("connections") or [])


def _retired(record: Dict[str, Any], standing: str) -> Dict[str, Any]:
    """A card that will never post (another release or installation, a starter item that ended skipped or failed, a
    route that refused it): its code leaves the record but keeps its digest, so the private link the owner was shown at
    Finish stays the only one the skill binds until a binding spends it (Telegram: ``TELEGRAM_PAIRING_SPENT``) or an
    owner uninstall retires the card (``retire_uninstalled_cards``)."""
    import hashlib

    retired = {key: value for key, value in record.items() if key != "code"}
    if isinstance(record.get("code"), str) and _CODE.fullmatch(record["code"]):
        retired["pairing_digest"] = hashlib.sha256(record["code"].encode("utf-8")).hexdigest()
    return {**retired, "post": standing}


def retire_uninstalled_cards(marker: Dict[str, Any], name: str, removed: Optional[Dict[str, Any]]) -> List[Any]:
    """The connections after a confirmed owner uninstall of ``name``: a card bound to the removed installation (a
    settle bound it, or ``removed``, the install record just cleared, was this Reset's built-in landing) is retired
    and its pairing code leaves the record; a card whose own installation has not landed yet keeps waiting."""
    landing = removed or {}
    records = []
    for record in marker.get("connections") or []:
        if (isinstance(record, dict) and record.get("skill") == name
                and record.get("reset_id") == marker.get("reset_id")
                and (record.get("post") in ("pending", "waiting") or "pairing_digest" in record)
                and (record.get("installation") or "pairing_digest" in record
                     or ((landing.get("source") or {}).get("kind") == "builtin"
                         and landing.get("starter_reset_id") == record.get("reset_id")))):
            kept = {key: value for key, value in record.items() if key not in ("code", "pairing_digest")}
            post = record["post"] if record.get("post") not in ("pending", "waiting") else \
                "failed: the owner uninstalled the skill"
            record = {**kept, "post": post}
        records.append(record)
    return records


def _settle_records(drive_root: pathlib.Path, *, post: Optional[Send]) -> List[Dict[str, Any]]:
    from ouroboros.skill_starter import read_marker

    marker = read_marker(drive_root)
    for record in marker.get("connections") or []:
        if not isinstance(record, dict) or record.get("post") not in ("pending", "waiting"):
            continue
        name = str(record.get("skill") or "")
        if record.get("reset_id") != marker.get("reset_id"):
            continue
        standing, chosen = _installation(drive_root, record, marker)
        if standing == "wait":
            continue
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
    "api_connection_identity", "awaited_code_digest", "card_keys", "completion_settings", "declared_card",
    "guard_completion", "parse_connections", "record_consent", "retire_uninstalled_cards", "settle", "settle_later",
    "starter_connection",
]
