"""Owner-local UI preference endpoints, stored in ``state/ui_preferences.json``.

Keys: ``voice`` (``stt``, ``tts``, ``tts_voice``), ``contributions``, ``widget_order``, ``widget_size``, ``widget_start_mode`` (values from
``extension_ui_validation.WIDGET_START_MODES``), ``nested_subagents_expanded``, the
empty-Main ``welcome`` copy, the two side-section widths, the read cursors,
``read_ahead_revisions``, up to four recent model routes (``model_recents``) and the
owner's pinned model routes (``model_pins``). ``read_ahead_revisions`` and ``model_recents`` are
server-written: a POST naming either or an unknown key answers 400. ``model_pins`` changes only by
``pin``/``unpin`` route lists, never as a whole list.
``shared_read`` (row addresses) is an input only: the host records it as read-ahead.
Only an absent file is new: a GET of a saved one it cannot read answers the defaults with ``unreadable: true``.
GET names a readable saved document's normalized JSON with a weak ``ETag``. A matching ``If-None-Match``
gets an empty 304; identical bytes on a fresh read let it skip parsing and normalization too.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import pathlib
import threading
import weakref
from contextlib import contextmanager
from itertools import islice
from typing import Any

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.extension_ui_validation import WIDGET_START_MODES
from ouroboros.installation_stop import confirm_absent
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.store import StoreError
from ouroboros.gateway._helpers import json_error, request_drive_root, request_json_or, run_sync_to_completion
from ouroboros.utils import atomic_write_json, read_json_dict, read_json_strict, read_text_across_replace

log = logging.getLogger(__name__)
_READ_HEADERS = {"Cache-Control": "private, no-store"}
# Only holders and waiters keep a lock alive. A contended lock itself retains its loop.
_POST_LOCKS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_POST_LOCKS_GUARD = threading.Lock()

DEFAULT_UI_PREFERENCES: dict[str, Any] = {
    "widget_order": [],
    # Engine choices are contribution keys; tts_voice is the chosen provider's voice id
    # (empty = the provider's own pick, a voice on this device).
    "voice": {"stt": "", "tts": "", "tts_voice": ""},
    "contributions": {"hidden": [], "order": []},
    # Owner override of a widget card's launch policy, keyed "<skill>:<tab_id>" with a
    # value from the validator's WIDGET_START_MODES. Bounds only: keys are never
    # checked against live widgets, so a temporarily disabled or removed skill keeps
    # the owner's choice instead of losing it with the next discovery.
    "widget_start_mode": {},
    # Owner size of a Widgets card, keyed like widget_start_mode: {"w": masonry columns the
    # card spans, 12 = full width, 0 = the author's span; "h": the content's height in px,
    # 0 = as tall as its content}. The two are independent; a size with neither is no size.
    # A POST merges by key and a null value deletes one (author width, natural height); keys
    # are never checked against live widgets. Semantics: docs/DESIGN.md "Widgets board".
    "widget_size": {},
    "nested_subagents_expanded": False,
    # Resizable side sections (0 = use the CSS default). Clamped to sane ranges so
    # a stored value can never collapse or run away with the layout.
    "sidebar_width": 0,
    "project_panel_width": 0,
    # Monotonic, server-clamped read cursors. A Project is unread exactly when its
    # durable visible_revision is greater than this value.
    # ABI 7.0 (ABI-3): the retired ``project_last_viewed`` / ``project_hidden``
    # one-minor no-op inputs are gone — an incoming key answers the ordinary
    # unknown-key 400, a stored legacy key is ignored on read and dropped on
    # the next write (``project_seen_revision`` is the replacement).
    "project_seen_revision": {},
    # Main's read cursor, the same monotonic, server-clamped kind against the dialogue store's
    # room revision of chat 1. None until a client first sets it to what Main holds then, as the
    # per-window count this replaced started at zero (DESIGN "Unread").
    "main_seen_revision": None,
    # One message shown in two rooms is read once (DESIGN "Unread"): a client that showed the whole
    # message posts its address (``shared_read``); the host records, per room it counted in (its
    # ``room_revisions`` stamp), that revision as read without moving the cursor, as closed intervals
    # {"<chat_id>": [[from, to], ...]}. Lossless: only that room's own cursor covering a range drops
    # it. Host-owned: a POST naming this key answers 400.
    "read_ahead_revisions": {},
    # Main's empty-state copy, a hidden install-wide preference (no Settings control):
    # never a model reply or a chat-history row.
    "welcome": {"mode": "default", "text": ""},
    # Server-written owner choices, newest first; suggestions never authorize a model.
    "model_recents": [],
    # Routes the owner pinned in the Model sheet, in the order pinned: a model through its source (a named
    # connection is part of the route), never an account, tier or effort. A pin chooses nothing and no catalog
    # filters it; a POST pins or unpins single routes (``model_pins.pin`` / ``.unpin``) under the lock.
    "model_pins": [],
}
_KNOWN_KEYS = frozenset(DEFAULT_UI_PREFERENCES)
_MAX_WIDGET_ORDER_ITEMS = 200
_MAX_WIDGET_START_MODE_ITEMS = 200
_MAX_WIDGET_KEY_LENGTH = 200
_MAX_WIDGET_SIZE_ITEMS = 200
WIDGET_GRID_COLUMNS = 12  # the bound of w and its full-width value (web/modules/widget_size.js WIDGET_FULL_SPAN)
WIDGET_HEIGHT_MIN, WIDGET_HEIGHT_MAX = 120, 8192  # bounds of a set h (widget_size.js WIDGET_HEIGHT_MIN / _MAX)
_SIDEBAR_WIDTH_MIN, _SIDEBAR_WIDTH_MAX = 180, 560
_PROJECT_PANEL_WIDTH_MIN, _PROJECT_PANEL_WIDTH_MAX = 320, 1100
_MAX_PROJECT_CURSORS = 1000
_MAX_PROJECT_ID_LENGTH = 64
_MAX_WELCOME_CHARS = 500
_MAX_SHARED_READS = 64  # addresses one POST may name; recorded facts are never capped
_MAX_MODEL_RECENTS = 4
_MAX_MODEL_PINS = 24
_MAX_CONTRIBUTION_KEYS = 64  # the bound _normalize_preferences enforces on contributions lists


def _contribution_visibility_ops(body: dict[str, Any]) -> dict[str, list[str]]:
    """Pop the atomic ``contributions.hide`` / ``contributions.show`` key lists from a POST body.

    They change single keys of ``contributions.hidden`` under the preferences lock, so two windows that hide
    different controls never overwrite each other's choice; the full-list ``hidden`` form stays as it was."""
    group = body.get("contributions")
    if not isinstance(group, dict):
        return {}
    ops: dict[str, list[str]] = {}
    for op in ("hide", "show"):
        if op not in group:
            continue
        values = group.pop(op)
        if (not isinstance(values, list) or len(values) > _MAX_CONTRIBUTION_KEYS
                or any(not isinstance(v, str) or not v.strip() or len(v) > 120 for v in values)):
            raise ValueError(f"contributions.{op} must be a list of at most {_MAX_CONTRIBUTION_KEYS} keys of at most 120 characters")
        ops[op] = list(dict.fromkeys(v.strip() for v in values))
    if ops and not group:
        body.pop("contributions")
    return ops


def _route_of(value: Any) -> dict[str, Any]:
    """One model route ``{model, use_local}`` through the one route grammar; ``ValueError`` names the fault."""
    from ouroboros.composer_cognition import normalize_model_choice

    if not isinstance(value, dict):
        raise ValueError("a model route is an object with model and use_local")
    choice = normalize_model_choice({**value, "kind": "model"})
    return {key: choice[key] for key in ("model", "use_local")}


def _model_pin_ops(body: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Pop the atomic ``model_pins.pin`` / ``model_pins.unpin`` route lists from a POST body.

    Each pins or unpins single routes under the preferences lock, so two windows never overwrite each
    other's pins; the whole list is never posted (it would drop what another window pinned meanwhile)."""
    if "model_pins" not in body:
        return {}
    group = body.pop("model_pins")
    if not isinstance(group, dict) or not group or set(group) - {"pin", "unpin"}:
        raise ValueError("model_pins changes by pin and unpin lists of routes, never as a whole list")
    ops: dict[str, list[dict[str, Any]]] = {}
    for op in ("pin", "unpin"):
        values = group.get(op, [])
        if not isinstance(values, list) or len(values) > _MAX_MODEL_PINS:
            raise ValueError(f"model_pins.{op} must be a list of at most {_MAX_MODEL_PINS} routes")
        ops[op] = [_route_of(value) for value in values]
    return ops


@contextmanager
def _preferences_lock(path: pathlib.Path):
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    lock_path = path.with_name(path.name + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = acquire_exclusive_file_lock(lock_path, timeout_sec=4.0, recover_released=True)
    if fd is None:
        raise TimeoutError(f"could not lock UI preferences: {lock_path}")
    try:
        yield
    finally:
        release_exclusive_file_lock(lock_path, fd)


def _normalize_width(value: Any, lo: int, hi: int) -> int:
    """0 means 'use the CSS default'; any other value is clamped to [lo, hi]."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError("width must be an integer")
    if n <= 0:
        return 0
    return max(lo, min(hi, n))


def _normalize_widget_size(value: Any) -> dict[str, dict[str, int] | None]:
    """Owner card sizes clamped to the board; ``None`` is a key a POST deletes, as is a size with neither axis set."""
    if not isinstance(value, dict):
        raise ValueError("widget_size must be an object of {widget_key: {w, h}}")
    sizes: dict[str, dict[str, int] | None] = {}
    for widget_key, size in list(value.items())[:_MAX_WIDGET_SIZE_ITEMS]:
        key = str(widget_key or "").strip()
        if not key or len(key) > _MAX_WIDGET_KEY_LENGTH:
            continue
        if size is None:
            sizes[key] = None
            continue
        w, h = (size.get("w"), size.get("h", 0)) if isinstance(size, dict) else (None, None)
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in (w, h)):
            raise ValueError("widget_size values must be null or objects of integer w and h")
        w = max(0, min(WIDGET_GRID_COLUMNS, w))
        h = 0 if h <= 0 else max(WIDGET_HEIGHT_MIN, min(WIDGET_HEIGHT_MAX, h))
        sizes[key] = {"w": w, "h": h} if w or h else None
    return sizes


def _normalize_preferences(
    raw: dict[str, Any] | None,
    *,
    fill_defaults: bool = True,
) -> dict[str, Any]:
    prefs = copy.deepcopy(DEFAULT_UI_PREFERENCES) if fill_defaults else {}
    if not isinstance(raw, dict):
        return prefs
    for group, keys in (("voice", ("stt", "tts", "tts_voice")), ("contributions", ("hidden", "order"))):
        if group not in raw:
            continue
        value = raw[group]
        if not isinstance(value, dict) or any(key not in keys for key in value):
            raise ValueError(f"{group} must be an object using only {', '.join(keys)}")
        cleaned = dict(prefs.get(group, {}))
        for key, item in value.items():
            if group == "contributions":
                if not isinstance(item, list) or len(item) > 64:
                    raise ValueError(f"{group}.{key} must be a list of at most 64 keys")
                values = item
            else:
                values = [item]
            if any(not isinstance(v, str) or len(v) > 120 for v in values):
                raise ValueError(f"{group}.{key} keys must be strings of at most 120 characters")
            try:
                for v in values:
                    v.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError(f"{group}.{key} keys must be valid Unicode") from None
            cleaned[key] = list(dict.fromkeys(values)) if group == "contributions" else item
        prefs[group] = cleaned
    if "widget_order" in raw:
        value = raw.get("widget_order")
        if value is None:
            prefs["widget_order"] = []
        elif not isinstance(value, list):
            raise ValueError("widget_order must be a list of strings")
        else:
            result: list[str] = []
            seen: set[str] = set()
            for item in value[:_MAX_WIDGET_ORDER_ITEMS]:
                if not isinstance(item, str):
                    raise ValueError("widget_order must be a list of strings")
                key = item.strip()
                if not key or len(key) > _MAX_WIDGET_KEY_LENGTH or key in seen:
                    continue
                seen.add(key)
                result.append(key)
            prefs["widget_order"] = result
    if "widget_start_mode" in raw:
        value = raw.get("widget_start_mode")
        if value is None:
            prefs["widget_start_mode"] = {}
        elif not isinstance(value, dict):
            raise ValueError("widget_start_mode must be an object of {widget_key: mode}")
        else:
            modes: dict[str, str] = {}
            for widget_key, mode in list(value.items())[:_MAX_WIDGET_START_MODE_ITEMS]:
                key = str(widget_key or "").strip()
                if not key or len(key) > _MAX_WIDGET_KEY_LENGTH:
                    continue
                # Trim like the validator trims ``render.start``; non-strings still fail below.
                mode = str(mode).strip()
                if mode not in WIDGET_START_MODES:
                    raise ValueError(
                        f"widget_start_mode values must be one of {list(WIDGET_START_MODES)}"
                    )
                modes[key] = mode
            prefs["widget_start_mode"] = modes
    if "widget_size" in raw:
        value = raw.get("widget_size")
        prefs["widget_size"] = {} if value is None else _normalize_widget_size(value)
    if "model_recents" in raw:
        from ouroboros.composer_cognition import normalize_model_choice

        routes = []
        value = raw["model_recents"]
        for item in value if isinstance(value, list) else []:
            try:
                choice = normalize_model_choice({**item, "kind": "model"})
            except (TypeError, ValueError):
                continue
            route = {key: choice[key] for key in ("model", "use_local")}
            if route not in routes:
                routes.append(route)
            if len(routes) == _MAX_MODEL_RECENTS:
                break
        prefs["model_recents"] = routes
    if "model_pins" in raw:  # stored state only: a POST changes it by pin/unpin (``_model_pin_ops``)
        pins = []
        value = raw["model_pins"]
        for item in value if isinstance(value, list) else []:
            try:
                route = _route_of(item)
            except (TypeError, ValueError):
                continue
            if route not in pins:
                pins.append(route)
            if len(pins) == _MAX_MODEL_PINS:
                break
        prefs["model_pins"] = pins
    if "nested_subagents_expanded" in raw:
        value = raw.get("nested_subagents_expanded")
        if not isinstance(value, bool):
            raise ValueError("nested_subagents_expanded must be a boolean")
        prefs["nested_subagents_expanded"] = value
    if "sidebar_width" in raw:
        prefs["sidebar_width"] = _normalize_width(raw.get("sidebar_width"), _SIDEBAR_WIDTH_MIN, _SIDEBAR_WIDTH_MAX)
    if "project_panel_width" in raw:
        prefs["project_panel_width"] = _normalize_width(raw.get("project_panel_width"), _PROJECT_PANEL_WIDTH_MIN, _PROJECT_PANEL_WIDTH_MAX)
    if "project_seen_revision" in raw:
        value = raw.get("project_seen_revision")
        if value is None:
            prefs["project_seen_revision"] = {}
        elif not isinstance(value, dict):
            raise ValueError("project_seen_revision must be an object of {project_id: revision}")
        else:
            cleaned: dict[str, int] = {}
            for pid, revision in islice(value.items(), _MAX_PROJECT_CURSORS):
                key = str(pid or "").strip()
                if not key or len(key) > _MAX_PROJECT_ID_LENGTH:  # a prefix can be another room
                    continue
                try:
                    cleaned[key] = max(0, int(revision or 0))
                except (TypeError, ValueError, OverflowError):
                    raise ValueError("project_seen_revision values must be integers")
            prefs["project_seen_revision"] = cleaned
    if "main_seen_revision" in raw:
        value = raw.get("main_seen_revision")
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("main_seen_revision must be an integer or null")
        prefs["main_seen_revision"] = None if value is None else max(0, value)
    if "read_ahead_revisions" in raw:  # stored state only: the POST handler refuses it as input
        value = raw["read_ahead_revisions"]
        if not isinstance(value, dict):
            raise ValueError("read_ahead_revisions must be an object of {chat_id: [[from, to], ...]}")
        prefs["read_ahead_revisions"] = {str(chat): spans for chat, item in value.items()
                                         if str(chat).lstrip("-").isdigit() and (spans := _merged(item))}
    if "welcome" in raw:
        value = raw["welcome"]
        if not isinstance(value, dict) or set(value) != {"mode", "text"}:
            raise ValueError("welcome must have exactly mode and text")
        mode, text = value["mode"], value["text"]
        if mode not in ("default", "hidden", "custom") or not isinstance(text, str):
            raise ValueError("welcome mode or text is invalid")
        if len(text) > _MAX_WELCOME_CHARS:
            raise ValueError("welcome text must be at most 500 characters")
        if mode == "custom" and not text.strip():
            raise ValueError("welcome custom text must be nonblank")
        try:
            # A parsed lone surrogate ("\ud800") is a str but not UTF-8: refused here,
            # the response and the save would fail only after the merge.
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("welcome text must be valid Unicode") from None
        prefs["welcome"] = {"mode": mode, "text": text}
    return prefs


def _merged(intervals: Any) -> list[list[int]]:
    """Closed revision intervals, sorted and merged (adjacent ones join); malformed entries drop."""
    spans = sorted((int(lo), int(hi)) for lo, hi in (item for item in intervals or () if isinstance(item, (list, tuple))
                                                      and len(item) == 2 and all(type(v) is int and v > 0 for v in item))
                   if lo <= hi)
    merged: list[list[int]] = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _room_revision(drive_root: Any, chat_id: int) -> int:
    """The dialogue store owns the count. A Project's registry row can carry an old import value."""
    from ouroboros import dialogue_store

    room = dialogue_store.room(drive_root, chat_id)
    revision = 0 if room is None else room.get("revision")
    if type(revision) is not int or revision < 0:
        raise StoreError("invalid room revision")
    return revision


def _shared_revisions(drive_root: Any, addresses: list[str]) -> dict[int, set[int]]:
    """Only a resolved row's own stamp says where it counted. Group before looking up any room."""
    from ouroboros.chat_chain import RowChatOutOfRange, resolve_row

    stamped: dict[int, set[int]] = {}
    for address in dict.fromkeys(addresses):
        try:
            row, _resolution = resolve_row(drive_root, address)
        except RowChatOutOfRange as exc:
            raise ValueError("shared_read chat id is out of range") from exc
        stamp = (row or {}).get("room_revisions")
        if not isinstance(stamp, dict):
            continue
        for key, revision in stamp.items():
            if type(revision) is not int or revision <= 0:
                continue
            try:
                chat = int(key)
            except (TypeError, ValueError):
                continue
            if 0 < chat < 2**63 and str(chat) == key:  # visible, canonical SQLite room id
                stamped.setdefault(chat, set()).add(revision)
    return stamped


def _merge_reads(drive_root: Any, prefs: dict, incoming: dict, addresses: list[str]) -> None:
    """Merge under the preferences lock. Read each addressed room once, after resolving the rows."""
    from ouroboros.projects_registry import read_mark_rooms

    stamped = _shared_revisions(drive_root, addresses) if addresses else {}
    held: dict[int, int] = {}
    requested = incoming.pop("project_seen_revision", {})
    try:
        projects, reserved = read_mark_rooms(drive_root, requested, stamped.keys() - {WEB_UI_CHAT_ID})
    except (ValueError, OSError, StoreError, RecursionError) as exc:
        raise StoreError("cannot verify the Project address") from exc
    if requested:
        seen = prefs["project_seen_revision"]
        for pid, revision in requested.items():  # keep the request's insertion order at the cursor bound
            chat = projects.get(pid)
            if chat is None or not WEB_UI_CHAT_ID < chat < 2**63:  # a legacy Project cannot read Main
                continue
            held[chat] = _room_revision(drive_root, chat)
            seen[pid] = max(seen.get(pid, 0), min(revision, held[chat]))
        if len(seen) > _MAX_PROJECT_CURSORS:
            prefs["project_seen_revision"] = dict(list(seen.items())[-_MAX_PROJECT_CURSORS:])
    main = incoming.pop("main_seen_revision", None)
    if main is not None:
        # Main's cursor alone tolerates an unavailable store. A shared read must be retryable.
        current = (_room_revision(drive_root, WEB_UI_CHAT_ID) if WEB_UI_CHAT_ID in stamped
                   else main_room_revision(drive_root))
        if current is not None:
            held[WEB_UI_CHAT_ID] = current
            prefs["main_seen_revision"] = max(prefs["main_seen_revision"] or 0, min(main, current))

    ahead = prefs["read_ahead_revisions"]
    chats = list(stamped)
    chats.extend(chat for chat in held if chat not in stamped and str(chat) in ahead)
    for chat in chats:
        if chat == WEB_UI_CHAT_ID:
            cursor = prefs["main_seen_revision"] or 0
        elif chat in reserved:
            cursor = prefs["project_seen_revision"].get(reserved[chat], 0)
        else:
            continue
        visible = held[chat] if chat in held else _room_revision(drive_root, chat)
        cursor = min(cursor, visible)
        key = str(chat)
        spans = ahead.get(key, [])
        additions = [[rev, rev] for rev in stamped.get(chat, ()) if cursor < rev <= visible]
        if additions:
            spans = _merged([*spans, *additions])
        remaining = [[max(lo, cursor + 1), hi] for lo, hi in spans if hi > cursor]
        if remaining:
            ahead[key] = remaining
        else:
            ahead.pop(key, None)


def read_ahead_spans(drive_root: Any, chat_id: Any) -> list[list[int]]:
    """One room's recorded read-ahead revisions (``read_ahead_revisions``); none when unreadable."""
    try:
        stored = _stored_preferences(pathlib.Path(drive_root) / "state" / "ui_preferences.json")
    except Exception:
        return []
    return list(stored.get("read_ahead_revisions", {}).get(str(chat_id), []))


def main_room_revision(drive_root: Any) -> int | None:
    """Main's room revision in the dialogue store (its standalone messages), None while unreadable."""
    try:
        return _room_revision(drive_root, WEB_UI_CHAT_ID)
    except Exception:
        return None


def _read_preferences_bytes(path: pathlib.Path) -> bytes | None:
    """Read a regular file once; only confirmed absence returns None."""
    try:
        if path.is_file():
            if IS_WINDOWS:  # an open can meet a concurrent replace even when both versions are intact
                return read_text_across_replace(path).encode("utf-8")
            return path.read_bytes()
    except FileNotFoundError:
        pass
    # is_file() can swallow lookup failures; Windows also reports a non-directory parent as not found.
    confirm_absent(path)
    return None


def _stored_preferences(path: pathlib.Path) -> dict[str, Any]:
    """Saved preferences; ``None`` from the read (absent, unreadable or no object) is the defaults."""
    return _preferences_of(read_json_dict(path))


def _preferences_to_change(path: pathlib.Path) -> dict[str, Any]:
    """What a write starts from. A read that failed raises its ``OSError``: from the defaults the write would keep its
    own group and lose every other choice. A damaged file holds none of them, and starts anew."""
    return _preferences_of(read_json_strict(path, anew=True))


def _preferences_of(stored: dict[str, Any] | None) -> dict[str, Any]:
    """``welcome`` has no Settings control and is edited by hand, so
    a value the POST contract would refuse reads as the default instead of taking every
    other key down with it; the next write stores that default."""
    if stored is not None and "welcome" in stored:
        try:
            _normalize_preferences({"welcome": stored["welcome"]}, fill_defaults=False)
        except ValueError:
            stored = {key: value for key, value in stored.items() if key != "welcome"}
    return _normalize_preferences(stored)


def record_model_recent(drive_root: Any, model: str, use_local: bool = False) -> None:
    """Record an owner model act in the shared bounded store, under its existing lock."""
    from ouroboros.composer_cognition import normalize_model_choice

    choice = normalize_model_choice({"kind": "model", "model": model, "use_local": use_local})
    route = {key: choice[key] for key in ("model", "use_local")}
    path = pathlib.Path(drive_root) / "state" / "ui_preferences.json"
    with _preferences_lock(path):
        prefs = _preferences_to_change(path)
        prefs["model_recents"] = [route, *(item for item in prefs["model_recents"] if item != route)][:_MAX_MODEL_RECENTS]
        atomic_write_json(path, prefs, trailing_newline=True)


def _read_preferences(path: pathlib.Path, asked: set[str],
                      memo: tuple[bytes, str] | None) -> tuple[Response, tuple[bytes, str] | None]:
    """Read, normalize and encode in the pool. Only the loop updates the app's validator and warning state."""
    data = _read_preferences_bytes(path)
    if data is None:
        return JSONResponse(_preferences_of(None), headers=_READ_HEADERS), None
    digest = hashlib.sha256(data).digest()
    if memo is not None and memo[0] == digest and memo[1].removeprefix("W/") in asked:
        tag = memo[1]
    else:
        stored = json.loads(data.decode("utf-8"))
        if not isinstance(stored, dict):
            raise ValueError("saved preferences must be a JSON object")
        response = JSONResponse(_preferences_of(stored), headers=_READ_HEADERS)
        tag = f'W/"{hashlib.sha256(response.body).hexdigest()}"'
        if tag.removeprefix("W/") not in asked:
            response.headers["ETag"] = tag
            return response, (digest, tag)
    return Response(status_code=304, headers={**_READ_HEADERS, "ETag": tag}), (digest, tag)


async def api_ui_preferences_get(request: Request) -> Response:
    path = request_drive_root(request) / "state" / "ui_preferences.json"
    # Compare named tags weakly. A wildcard does not identify a copy the client holds.
    asked = {
        item.strip().removeprefix("W/")
        for field in request.headers.getlist("if-none-match")
        for item in field.split(",")
    } if request.method == "GET" else set()
    state = request.app.state
    try:
        response, memo = await run_in_threadpool(_read_preferences, path, asked, getattr(state, "ui_preferences_etag", None))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        # The defaults stand in for a saved file that cannot be read, or that may exist where it cannot be looked up
        # (without rewriting its bytes); they are not owner choices (Costs starts no widget on them).
        if not getattr(state, "ui_preferences_unreadable", False):
            state.ui_preferences_unreadable = True
            log.warning("Could not load UI preferences %s", path, exc_info=True)
        return JSONResponse({**DEFAULT_UI_PREFERENCES, "unreadable": True}, headers=_READ_HEADERS)
    if memo is not None:
        state.ui_preferences_etag = memo  # file digest and response tag, never either body
    state.ui_preferences_unreadable = False
    return response


async def api_ui_preferences_post(request: Request) -> JSONResponse:
    body = await request_json_or(request, None)
    if not isinstance(body, dict):
        return json_error("request body must be a JSON object", 400)
    # Queue in body order before dispatch. The file lock covers other writers but cannot order workers.
    root = request_drive_root(request)
    with _POST_LOCKS_GUARD:
        lock = _POST_LOCKS.setdefault((asyncio.get_running_loop(), root), asyncio.Lock())
    async with lock:
        return await run_sync_to_completion(_post_preferences, root, body)


def _post_preferences(drive_root: pathlib.Path, body: dict) -> JSONResponse:
    """One worker owns the locked merge and the notification after a successful write, even on cancellation."""
    shared = body.pop("shared_read", None)
    unknown = sorted(set(body) - _KNOWN_KEYS)
    if unknown:
        return json_error(f"unknown ui preference key: {unknown[0]}", 400)
    if "model_recents" in body:
        return json_error("model_recents is recorded by the host on owner model choices", 400)
    if "read_ahead_revisions" in body:
        return json_error("read_ahead_revisions is recorded by the host; post shared_read addresses", 400)
    if shared is not None and (not isinstance(shared, list) or len(shared) > _MAX_SHARED_READS
                               or any(not isinstance(item, str) or not item.startswith("row:") for item in shared)):
        return json_error(f"shared_read must be a list of at most {_MAX_SHARED_READS} row addresses", 400)
    path = drive_root / "state" / "ui_preferences.json"
    changed = [group for group in ("contributions", "model_pins") if group in body]
    try:
        visibility = _contribution_visibility_ops(body)
        pins = _model_pin_ops(body)
        with _preferences_lock(path):
            prefs = _preferences_to_change(path)
            incoming = _normalize_preferences(body, fill_defaults=False)
            for group in ("voice", "contributions"):
                if group in incoming:
                    prefs[group] = {**prefs[group], **incoming.pop(group)}
            if visibility:
                hidden = [key for key in prefs["contributions"].get("hidden", []) if key not in visibility.get("show", [])]
                hidden += [key for key in visibility.get("hide", []) if key not in hidden]
                if len(hidden) > _MAX_CONTRIBUTION_KEYS:
                    raise ValueError(f"contributions.hidden holds at most {_MAX_CONTRIBUTION_KEYS} keys")
                prefs["contributions"] = {**prefs["contributions"], "hidden": hidden}
            if pins:
                kept = [route for route in prefs["model_pins"] if route not in pins["unpin"]]
                for route in pins["pin"]:  # a route named twice in one write is pinned once
                    if route not in kept:
                        kept.append(route)
                if len(kept) > _MAX_MODEL_PINS:
                    raise ValueError(f"at most {_MAX_MODEL_PINS} models can be pinned; unpin one first")
                prefs["model_pins"] = kept
            if shared or "project_seen_revision" in incoming or "main_seen_revision" in incoming:
                _merge_reads(drive_root, prefs, incoming, shared or [])
            if "widget_size" in incoming:
                # Merge by card: a write names only the cards it changes, a null value
                # deletes one, a null map clears them all. A changed key moves last,
                # so the bound keeps the most recently sized cards.
                sizes = {} if body.get("widget_size") is None else {
                    key: size for key, size in prefs["widget_size"].items() if size is not None
                }
                for key, size in incoming.pop("widget_size").items():
                    sizes.pop(key, None)
                    if size is not None:
                        sizes[key] = size
                prefs["widget_size"] = dict(list(sizes.items())[-_MAX_WIDGET_SIZE_ITEMS:])
            prefs.update(incoming)
            atomic_write_json(path, prefs, trailing_newline=True)
    except ValueError as exc:
        return json_error(str(exc), 400)
    except OSError as exc:  # busy, not read or not written: nothing was saved
        return json_error(str(exc), 503)
    except StoreError as exc:
        return json_error(f"dialogue history unavailable: {exc}", 503)
    if changed:
        # Other windows re-read the named groups (one coalesced read each): contributions, the pinned models.
        try:
            from ouroboros.gateway.ws import broadcast_ws_sync

            broadcast_ws_sync({"type": "ui_preferences_changed", "keys": changed})
        except Exception:  # a missing socket loop must not fail a committed write
            pass
    return JSONResponse({"ok": True, **prefs})


__all__ = [
    "DEFAULT_UI_PREFERENCES",
    "api_ui_preferences_get",
    "api_ui_preferences_post",
    "main_room_revision",
    "record_model_recent",
]
