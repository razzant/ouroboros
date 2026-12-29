"""Bounded non-secret standing store for per-route serving preferences.

Owner decisions 2026-12-05 (1A, 2B):
- Persisted at ``<data>/state/serving_preferences.json`` (atomic temp+rename under
  a lock, stat-gated memo, capped at ``MAX_SERVING_PREFERENCES`` entries, cleared by
  Reset, refuses writes under ``OUROBOROS_SETTINGS_SHA256`` pin).
- Integrating foci (Main, Project-room roots, Background Consciousness at Full
  autonomy) may write standing per-``(connection, model)`` OpenRouter preferences in
  every runtime mode (subject to owner Settings guardrails outside Cyber Pro).
- Fork 2B: a saved route preference applies to every call matching that exact
  ``(connection, model)`` route — Main, rooms, API subagents, Reviewers, Safety
  Supervisor, Light, nannies, and Background Consciousness.
- Explicit ``owner_words`` entries carry provenance ``by="owner_words"`` and reach
  running roots and descendants on their next eligible call.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import pathlib
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros.openrouter_routing import RouteOptionsError, canonicalize_provider_routing, validate_openrouter_route_options
from ouroboros.provider_models import parse_model_route
from ouroboros.utils import JsonDamaged, atomic_write_json, json_update_lock, read_json_strict, utc_now_iso

SCHEMA_VERSION = 1
MAX_SERVING_PREFERENCES = 256
PREFERENCES_REL_PATH = pathlib.Path("state") / "serving_preferences.json"
UNREADABLE = "serving_preferences_unreadable"  # the store is there and says nothing: never "no preferences"
UNREADABLE_WORDS = ("Saved provider preferences for OpenRouter can't be read, and they may limit who receives your messages, so "
                    "no conversation is sent there. Clear them in Dashboard › Costs › Provider preferences and tell Ouroboros again "
                    "what you still want, or repair state/serving_preferences.json.")
ROW_UNUSABLE_WORDS = ("This version can't use the provider preference saved for this model, and it may limit who receives your "
                      "messages. Update Ouroboros, or clear it in Dashboard › Costs › Provider preferences and tell Ouroboros "
                      "again what you still want.")

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
# Stat-gated process memo: {resolved_path_str: ((st_dev, st_ino, st_mtime_ns, st_size), parsed_entries_dict)}
_MEMO: Dict[str, Tuple[Tuple[int, int, int, int], Dict[str, Dict[str, Any]]]] = {}
# Process-local refusal caches: pinned-settings fallback for standing layers + work-layer refusals.
_PINNED_REFUSALS: Dict[Tuple[str, str], Dict[str, Any]] = {}
_WORK_REFUSALS: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
_SHED_STATUS_CODES = frozenset({400, 402, 403, 404, 422})


def preferences_path(drive_root: Any) -> pathlib.Path:
    """Canonical path to ``<data>/state/serving_preferences.json`` (resolving ``OUROBOROS_DATA_DIR`` dynamically)."""
    if drive_root:
        root = pathlib.Path(drive_root)
    else:
        env_dir = str(os.environ.get("OUROBOROS_DATA_DIR") or "").strip()
        if env_dir:
            root = pathlib.Path(env_dir)
        else:
            from ouroboros.config import DATA_DIR

            root = pathlib.Path(DATA_DIR)
    return root / PREFERENCES_REL_PATH


def canonical_route_key(route: str) -> str:
    """Normalize a route string into exact ``(connection, model)`` key, preserving ``:floor``/``:nitro`` variants.

    Examples:
    - ``"z-ai/glm-5.3"`` -> ``"openrouter::z-ai/glm-5.3"``
    - ``"openrouter::z-ai/glm-5.3"`` -> ``"openrouter::z-ai/glm-5.3"``
    - ``"openrouter@work::z-ai/glm-5.3"`` -> ``"openrouter@work::z-ai/glm-5.3"``
    """
    raw = str(route or "").strip()
    if not raw:
        return ""
    parsed = parse_model_route(raw, use_local=False)
    if not parsed.valid:
        return raw
    model = parsed.model.strip()
    if parsed.connection:
        return f"{parsed.kind}@{parsed.connection}::{model}"
    return f"{parsed.kind}::{model}"


def _stat_sig(st: os.stat_result) -> Tuple[int, int, int, int]:
    return (int(st.st_dev), int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))


def _read_store_unlocked(path: pathlib.Path, *, bypass_memo: bool = False) -> Dict[str, Dict[str, Any]]:
    """The saved rows, none only where nothing is saved; an unchanged file is not read again. A store that cannot be
    read, or is not one this version knows, raises ``RouteOptionsError`` (``UNREADABLE``), also where this process read
    an earlier one: somebody changed it, and nobody knows to what. A row this version cannot use stays in the store and
    is served to nobody."""
    key = str(path.resolve(strict=False))
    cached, sig = None if bypass_memo else _MEMO.get(key), None
    try:
        with contextlib.suppress(FileNotFoundError):  # absent, or a link whose volume is away: told apart below
            sig = _stat_sig(path.stat())
            if cached is not None and cached[0] == sig:
                return copy.deepcopy(cached[1])
        if (raw := read_json_strict(path)) is None:
            _MEMO.pop(key, None)
            return {}
        if raw.get("schema_version") != SCHEMA_VERSION or not isinstance(raw.get("routes"), dict):
            raise JsonDamaged(f"{path} is not a store of version {SCHEMA_VERSION}")
    except OSError as exc:
        log.warning("Provider preferences not read: %s", exc)
        raise RouteOptionsError(UNREADABLE, UNREADABLE_WORDS) from exc
    _MEMO[key] = (sig, copy.deepcopy(raw["routes"]))
    return raw["routes"]


def _usable(entry: Any) -> bool:
    """Whether this version can keep to every option of the row: a newer version's, or a hand edit, may say more."""
    options = entry.get("options") if isinstance(entry, dict) else None
    try:
        return isinstance(options, dict) and validate_openrouter_route_options(options) is not None
    except RouteOptionsError:
        return False


def _owners(entry: Any) -> bool:
    """Not a row I saved myself: my human's word, or one nobody can tell whose it is."""
    return not isinstance(entry, dict) or entry.get("by") != "mind"


def _write_store_unlocked(path: pathlib.Path, entries: Dict[str, Dict[str, Any]]) -> None:
    if (over := len(entries) - MAX_SERVING_PREFERENCES) > 0:  # the cap costs my own oldest rows, never my human's
        own = (row for row in entries if not _owners(entries[row]) and _usable(entries[row]))
        for row in sorted(own, key=lambda row: str(entries[row].get("updated_at") or ""))[:over]:
            entries.pop(row)
    key = str(path.resolve(strict=False))
    if not entries:  # nothing saved is no file: an empty one could still be damaged and hold every route
        with contextlib.suppress(OSError):  # another process reads it just now (Windows): then it is emptied below
            path.unlink(missing_ok=True)
            _MEMO.pop(key, None)
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": SCHEMA_VERSION, "routes": entries}
    atomic_write_json(path, payload, trailing_newline=True, fsync=True)  # a power loss must not empty it: unread, it holds the route
    try:
        _MEMO[key] = (_stat_sig(path.stat()), copy.deepcopy(entries))
    except OSError:
        _MEMO.pop(key, None)


def _settings_digest_pinned() -> bool:
    """Under ``OUROBOROS_SETTINGS_SHA256`` (pinned benchmark/isolated run), standing writes refuse."""
    return bool(str(os.environ.get("OUROBOROS_SETTINGS_SHA256") or "").strip())


def list_serving_preferences(drive_root: Any = None) -> List[Dict[str, Any]]:
    """All saved standing per-route serving preferences (sorted by route key) as the file holds them now, whatever this
    process remembers: the page they are cleared on must show what holds a request elsewhere. One this version cannot
    use is ``{"route", "unusable": true}``."""
    path = preferences_path(drive_root)
    with _LOCK:
        entries = _read_store_unlocked(path, bypass_memo=True)
    return [{**(entries[route_key] if _usable(entries[route_key]) else {"unusable": True}), "route": route_key}
            for route_key in sorted(entries)]


def get_serving_preference(route: str, drive_root: Any = None) -> Optional[Dict[str, Any]]:
    """Read one saved standing preference entry for exact ``(connection, model)`` route, or ``None``."""
    route_key = canonical_route_key(route)
    if not route_key:
        return None
    path = preferences_path(drive_root)
    with _LOCK:
        entries = _read_store_unlocked(path)
    if route_key not in entries:
        return None
    if not _usable(entries[route_key]):
        raise RouteOptionsError(UNREADABLE, ROW_UNUSABLE_WORDS)
    return {**copy.deepcopy(entries[route_key]), "route": route_key}


def save_serving_preference(
    route: str,
    options: Mapping[str, Any],
    *,
    by: str,
    why: str = "",
    task_id: str = "",
    owner_words: str = "",
    owner_words_basis: Optional[Mapping[str, Any]] = None,
    enforce_owner_protection: bool = False,
    drive_root: Any = None,
) -> Dict[str, Any]:
    """Atomically save or update one standing OpenRouter serving preference row.

    Serializes read-modify-write across threads and processes via ``json_update_lock`` +
    Windows-safe ``atomic_write_json``. Refuses under ``OUROBOROS_SETTINGS_SHA256`` pin.
    """
    if _settings_digest_pinned():
        raise RouteOptionsError(
            "settings_pinned",
            "Standing route preference writes are disabled while OUROBOROS_SETTINGS_SHA256 pins this run.",
        )
    route_key = canonical_route_key(route)
    parsed = parse_model_route(route_key, use_local=False)
    if not parsed.valid or parsed.kind != "openrouter":
        raise RouteOptionsError(
            "no_serving_choice_on_lane",
            f"Route '{route}' ({parsed.kind or 'unknown'}) does not support OpenRouter serving preferences.",
        )
    validated = validate_openrouter_route_options(options)
    if not validated:
        return clear_serving_preference(
            route_key,
            drive_root=drive_root,
            allow_owner_clear=not enforce_owner_protection or str(by or "").strip() == "owner_words",
        )

    path = preferences_path(drive_root)
    now = utc_now_iso()
    by_norm = str(by or "mind").strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, json_update_lock(path):
        entries = _read_store_unlocked(path, bypass_memo=True)
        previous = entries.get(route_key)
        if enforce_owner_protection and route_key in entries and _owners(previous) and by_norm != "owner_words":
            raise RouteOptionsError(
                "owner_words_protected",
                f"Standing preference on '{route_key}' was set from owner_words; "
                "cite owner_words to replace or clear it, or let your human clear it in Costs -> Provider preferences.",
            )
        replaced = (
            {
                "options": copy.deepcopy(previous.get("options") or {}),
                "by": previous.get("by", ""),
                "updated_at": previous.get("updated_at", ""),
            }
            if isinstance(previous, dict)
            else None
        )
        owner_words_clean = str(owner_words or "").strip()
        basis_meta: Optional[Dict[str, Any]] = None
        if isinstance(owner_words_basis, Mapping):
            basis_meta = {
                k: owner_words_basis[k]
                for k in ("source", "msg_id", "message_id", "row_address", "chat_id", "ts", "cited", "quoted")
                if k in owner_words_basis and owner_words_basis[k] not in (None, "")
            } or None
        record: Dict[str, Any] = {
            "options": canonicalize_provider_routing(validated),
            "by": by_norm,
            "why": str(why or "").strip()[:500],
            "task_id": str(task_id or "").strip()[:120],
            "updated_at": now,
            **({"owner_words": owner_words_clean} if owner_words_clean else {}),
            **({"owner_words_basis": basis_meta} if basis_meta else {}),
            **({"replaced": replaced} if replaced is not None else {}),
        }
        entries[route_key] = record
        _write_store_unlocked(path, entries)
        for key in [k for k in _PINNED_REFUSALS if k[0] == route_key]:
            _PINNED_REFUSALS.pop(key, None)
    return {"route": route_key, **copy.deepcopy(record)}


def clear_serving_preference(
    route: str = "",
    *,
    allow_owner_clear: bool = True,
    drive_root: Any = None,
) -> Dict[str, Any]:
    """Remove one route's standing preference (or all when ``route == ''``). Returns removed snapshot.

    My human's own "all" also starts a store that cannot be read anew; nobody else's word may, as the rows in it may
    be theirs."""
    if _settings_digest_pinned():
        raise RouteOptionsError(
            "settings_pinned",
            "Standing route preference writes are disabled while OUROBOROS_SETTINGS_SHA256 pins this run.",
        )
    path = preferences_path(drive_root)
    route_key = canonical_route_key(route) if route else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, json_update_lock(path):
        try:
            entries = _read_store_unlocked(path, bypass_memo=True)
        except RouteOptionsError:
            if route_key or not allow_owner_clear:
                raise
            entries = None
        if not route_key:
            if not allow_owner_clear and any(map(_owners, entries.values())):
                raise RouteOptionsError(
                    "owner_words_protected",
                    "Cannot clear owner_words standing preferences without owner authority.",
                )
            removed_count = len(entries or {})
            if entries != {}:
                _write_store_unlocked(path, {})
            _PINNED_REFUSALS.clear()
            return {"cleared": True, "route": "*", "removed_count": removed_count}
        cleared = route_key in entries
        if cleared and not allow_owner_clear and _owners(entries[route_key]):
            raise RouteOptionsError(
                "owner_words_protected",
                f"Standing preference on '{route_key}' was set from owner_words; "
                "cite owner_words to replace or clear it, or let your human clear it in Costs -> Provider preferences.",
            )
        removed = entries.pop(route_key, None)
        if cleared:
            _write_store_unlocked(path, entries)
        for key in [k for k in _PINNED_REFUSALS if k[0] == route_key]:
            _PINNED_REFUSALS.pop(key, None)
        return {
            "cleared": cleared,
            "route": route_key,
            **({"previous": copy.deepcopy(removed)} if cleared else {}),
        }


def resolve_standing_layers(route: str, drive_root: Any = None) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return ``(owner_words_options, mind_standing_options)`` for ``route`` from the standing store."""
    entry = get_serving_preference(route, drive_root=drive_root)
    if not entry:
        return None, None
    opts = entry.get("options")
    if not isinstance(opts, dict) or not opts:
        return None, None
    if _owners(entry):
        return copy.deepcopy(opts), None
    return None, copy.deepcopy(opts)


def is_standing_refused(
    entry: Optional[Mapping[str, Any]],
    connection_revision: str,
    *,
    route_key: str = "",
) -> Optional[Dict[str, Any]]:
    """Return active ``observed_refusal`` dict if ``entry`` is a mind layer yielding on ``connection_revision``."""
    rev = str(connection_revision or "").strip()
    if not rev or not isinstance(entry, Mapping) or _owners(entry):
        return None
    from ouroboros.route_health import _revision_is_current

    refusal = entry.get("observed_refusal")
    if not isinstance(refusal, Mapping) and route_key:
        with _LOCK:
            refusal = _PINNED_REFUSALS.get((canonical_route_key(route_key), rev))
    if not isinstance(refusal, Mapping):
        return None
    stored_rev = str(refusal.get("connection_revision") or "").strip()
    if stored_rev != rev or not _revision_is_current(stored_rev, rev):
        return None
    return dict(refusal)


def is_work_refused(route: str, work_options: Optional[Mapping[str, Any]], connection_revision: str) -> Optional[Dict[str, Any]]:
    """Return active work-layer refusal record if this exact work choice already yielded on ``connection_revision``."""
    rev = str(connection_revision or "").strip()
    rkey = canonical_route_key(route)
    if not rev or not rkey or not isinstance(work_options, Mapping) or not work_options:
        return None
    with _LOCK:
        rec = _WORK_REFUSALS.get((rkey, _canonical_json(dict(work_options)), rev))
    return dict(rec) if isinstance(rec, Mapping) else None


def resolve_standing_layers_for_dispatch(
    route: str,
    drive_root: Any = None,
    *,
    connection_revision: str = "",
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return ``(owner_words_options, mind_standing_options, refused_info)`` for dispatch.

    A mind-authored standing entry whose ``observed_refusal`` matches ``connection_revision``
    yields automatically (returning ``mind_standing_options=None`` and ``refused_info``) until
    re-saved, cleared, or the connection revision changes. ``owner_words`` entries never yield.
    """
    entry = get_serving_preference(route, drive_root=drive_root)
    if not entry:
        return None, None, None
    opts = entry.get("options")
    if not isinstance(opts, dict) or not opts:
        return None, None, None
    if _owners(entry):
        return copy.deepcopy(opts), None, None
    rkey = canonical_route_key(route)
    refused = is_standing_refused(entry, connection_revision, route_key=rkey)
    if refused is not None:
        return None, None, refused
    return None, copy.deepcopy(opts), None


def record_observed_refusal(
    route: str,
    *,
    connection_revision: str,
    status: int,
    words: str = "",
    drive_root: Any = None,
) -> bool:
    """Best-effort write of revision-bound ``observed_refusal`` onto a mind standing entry.

    Never raises and never crashes a succeeded send (falls back to process-local cache under
    ``OUROBOROS_SETTINGS_SHA256`` or on storage errors). Never modifies ``owner_words`` entries.
    """
    rkey = canonical_route_key(route)
    rev = str(connection_revision or "").strip()
    if not rkey or not rev:
        return False
    record = {
        "ts": utc_now_iso(),
        "status": int(status),
        "words": str(words or "")[:240],
        "connection_revision": rev,
    }
    if _settings_digest_pinned():
        with _LOCK:
            _PINNED_REFUSALS[(rkey, rev)] = record
        return True
    try:
        path = preferences_path(drive_root)
        with _LOCK, json_update_lock(path):
            entries = _read_store_unlocked(path, bypass_memo=True)
            entry = entries.get(rkey)
            if _owners(entry):
                return False
            entry["observed_refusal"] = record
            _write_store_unlocked(path, entries)
        return True
    except Exception:
        with _LOCK:
            _PINNED_REFUSALS[(rkey, rev)] = record
        return False


def prepare_dispatch_refusal_layers(
    route_model: str,
    route_key: str,
    target: Mapping[str, Any],
    *,
    drive_root: Any,
    work_opts: Optional[Dict[str, Any]],
    work_by: str,
) -> Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Resolve standing/work layers with revision-bound refusal yielding for ``llm_routing.openrouter_chat_routing``."""
    from ouroboros.route_health import connection_revision_key

    conn_rev = connection_revision_key(
        route_model, dispatch_account=str(target.get("dispatch_account") or ""),
        connection_document=str(target.get("connection_document") or ""), use_local=False)
    owner_words_opts, standing_opts, standing_refused = (None, None, None)
    if route_key:
        try:
            owner_words_opts, standing_opts, standing_refused = resolve_standing_layers_for_dispatch(
                route_key, drive_root=drive_root, connection_revision=conn_rev)
        except Exception as exc:  # said in the provenance (``stamp_refusal_drop_provenance``): a request with it does not leave
            log.warning("Provider preferences of %s could not be established", route_key, exc_info=True)
            standing_refused = {"code": UNREADABLE, "message": exc.message if isinstance(exc, RouteOptionsError) else UNREADABLE_WORDS}
    work_refused = None
    if work_by != "owner_words" and work_opts and (work_refused := is_work_refused(route_key, work_opts, conn_rev)):
        work_opts = None
    return conn_rev, owner_words_opts, standing_opts, work_opts, standing_refused, work_refused


def stamp_refusal_drop_provenance(
    provenance: Dict[str, str],
    standing_refused: Optional[Mapping[str, Any]],
    work_refused: Optional[Mapping[str, Any]],
) -> None:
    """Stamp ``_drop_code='serving_layer_refused'`` when a mind layer yielded due to an observed refusal, and
    ``UNREADABLE``, before anything else, when nobody could read what is saved for this route."""
    if (standing_refused or {}).get("code") == UNREADABLE:
        provenance.update(_dropped_layer="standing", _drop_code=UNREADABLE, _drop_message=standing_refused["message"])
        return
    refused = work_refused or standing_refused
    if refused and "_drop_code" not in provenance:
        provenance.update(
            _dropped_layer="work" if work_refused else "standing",
            _drop_code="serving_layer_refused",
            _drop_message=f"HTTP {refused.get('status')}: {refused.get('words') or 'provider refused'}".strip(),
        )


def attach_mind_layer_shed_context(
    target: Any,
    *,
    route_model: str,
    route_key: str,
    conn_rev: str,
    drive_root: Any,
    composed_provider: Mapping[str, Any],
    owner_baseline_provider: Mapping[str, Any],
    eff_work_mind: Optional[Mapping[str, Any]],
    standing_opts: Optional[Mapping[str, Any]],
    provenance: Optional[Mapping[str, Any]] = None,
) -> None:
    """Record owner baseline and active mind layer metadata on ``target`` for wire shedding."""
    if not isinstance(target, dict):
        return
    for k in ("_mind_routing_layer_active", "_owner_baseline_routing", "_mind_routing_route_key",
              "_mind_routing_connection_revision", "_mind_routing_drive_root", "_mind_routing_work_options"):
        target.pop(k, None)
    dropped = {part.strip() for part in str((provenance or {}).get("_dropped_layer") or "").split("+") if part.strip()}
    work_active = bool(eff_work_mind) and "work" not in dropped
    standing_active = bool(standing_opts) and "standing" not in dropped
    active_layer = "mind_work" if work_active else ("mind_standing" if standing_active else "")
    if not active_layer or dict(composed_provider) == dict(owner_baseline_provider):
        return
    target["_mind_routing_layer_active"] = active_layer
    target["_owner_baseline_routing"] = copy.deepcopy(dict(owner_baseline_provider))
    target["_mind_routing_route_key"] = route_key
    target["_mind_routing_connection_revision"] = conn_rev
    target["_mind_routing_drive_root"] = drive_root
    if active_layer == "mind_work":
        target["_mind_routing_work_options"] = copy.deepcopy(dict(eff_work_mind or {}))


def mind_layer_shed_kwargs(
    target: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    sent: Optional[Mapping[str, Any]] = None,
    failure: Optional[BaseException] = None,
    response: Any = None,
    rotate_affinity: Any = None,
) -> Optional[Tuple[Dict[str, Any], Tuple[int, str]]]:
    """Return ``(owner_baseline_kwargs, (status_code, words))`` for one differential wire retry, else ``None``.

    Only before work, for a refusal that dropping the active mind layer could cure.
    """
    if not isinstance(target, Mapping) or not target.get("_mind_routing_layer_active"):
        return None
    from ouroboros._usage_response import (failed_chat_completion_shows_work, provider_answer, provider_body_error,
                                          refusal_failure_payload, responses_body, typed_values)
    from ouroboros.failure_classification import raised_refusal_conflicts
    from ouroboros.llm_attempt import ProviderNotDispatched, _is_provider_policy_refusal, is_processing_refusal
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.openrouter_serving_fit import adds_room_after_refusal
    from ouroboros.route_health import (_CONTENT_POLICY_CODES, _is_tos_or_content_refusal, extract_provider_words,
                                        openrouter_key_limit, provider_content_refusal)
    from ouroboros.size_refusal import chat_overflow
    from ouroboros.transport_custody import returned_refusal_conflicts
    from ouroboros.usage_accounting import last_physical_attempt_capture

    status: Optional[int] = None
    codes: List[str] = []
    words = ""
    if failure is not None:
        if (_is_provider_policy_refusal(failure) or isinstance(failure, ProviderNotDispatched)
                or is_processing_refusal(failure) or getattr(failure, "stream_rejected", False)):
            return None
        if getattr(failure, "stream_incomplete", False) and not isinstance(failure, ProviderStreamError):
            return None
        body = refusal_failure_payload(failure)
        answer = provider_answer(body)
        raw_status = getattr(failure, "status_code", None) or getattr(getattr(failure, "response", None), "status_code", None)
        status = raw_status if type(raw_status) is int else answer.status
        if (status not in _SHED_STATUS_CODES or not answer.walk_complete
                or raised_refusal_conflicts(failure, status, payload=body)):
            return None
        codes = typed_values(failure, answer)
        words = extract_provider_words(exc=failure)
    elif response is not None:
        raw_body = response if isinstance(response, Mapping) else (
            response.model_dump() if callable(getattr(response, "model_dump", None)) else None
        )
        if (provider_body_error(raw_body) is None or failed_chat_completion_shows_work(raw_body)
                or (responses_body(raw_body) and raw_body["status"] != "failed")):
            return None
        answer = provider_answer(raw_body)
        raw_code = raw_body["error"].get("code")
        try:
            status = int(raw_code) if raw_code is not None and not isinstance(raw_code, bool) else None
        except (TypeError, ValueError, OverflowError):
            status = None  # retain the same status encodings as the existing layer rescue
        if (status not in _SHED_STATUS_CODES or not answer.walk_complete
                or returned_refusal_conflicts(last_physical_attempt_capture(), raw_body, status)):
            return None
        codes = answer.own_codes()
        words = extract_provider_words(payload=raw_body)
    else:
        return None
    if status == 402 and any(c.lower() == "openrouter_in_flight_budget" for c in codes):
        return None
    if answer.objects and openrouter_key_limit(target.get("provider"), status, answer.objects[0].value):
        return None
    if status == 403 and (provider_content_refusal(answer, status)
                          or _CONTENT_POLICY_CODES.intersection(code.lower() for code in codes)
                          or _is_tos_or_content_refusal(failure, words, "")):
        return None
    baseline = copy.deepcopy(dict(target.get("_owner_baseline_routing") or {}))
    wire = sent or payload
    if status in (400, 422) and (overflow := chat_overflow(answer, status, wire, codes)):
        if not adds_room_after_refusal(target, wire, baseline, *overflow):
            return None  # fit needs this refusal's measurements, not another copy of its input
    retry_payload = copy.deepcopy(dict(payload))
    extra = retry_payload.get("extra_body")
    if baseline:
        if not isinstance(extra, dict):
            extra = {}
            retry_payload["extra_body"] = extra
        extra["provider"] = baseline
    elif isinstance(extra, dict):
        extra.pop("provider", None)
        if not extra:
            retry_payload.pop("extra_body", None)
    if callable(rotate_affinity):
        rotate_affinity(retry_payload, target)
    return retry_payload, (int(status), words)


def record_mind_layer_shed_result(
    target: Mapping[str, Any],
    *,
    status_code: int,
    words: str = "",
    drive_root: Any = None,
) -> bool:
    """Persist ``observed_refusal`` after an owner-baseline retry succeeded.

    HTTP 402 (BYOK balance) rescues the current send without writing a durable refusal
    mark (credits can be topped up externally without changing ``connection_revision``).
    """
    if not isinstance(target, Mapping) or int(status_code) == 402:
        return False
    layer = str(target.get("_mind_routing_layer_active") or "")
    route_key = str(target.get("_mind_routing_route_key") or "")
    conn_rev = str(target.get("_mind_routing_connection_revision") or "")
    if not layer or not route_key or not conn_rev:
        return False
    if layer == "mind_standing":
        return record_observed_refusal(
            route_key,
            connection_revision=conn_rev,
            status=int(status_code),
            words=words,
            drive_root=drive_root or target.get("_mind_routing_drive_root"),
        )
    if layer == "mind_work":
        opts = target.get("_mind_routing_work_options")
        if isinstance(opts, Mapping) and opts:
            with _LOCK:
                if len(_WORK_REFUSALS) >= MAX_SERVING_PREFERENCES:
                    _WORK_REFUSALS.pop(next(iter(_WORK_REFUSALS)), None)
                _WORK_REFUSALS[(route_key, _canonical_json(dict(opts)), conn_rev)] = {
                    "ts": utc_now_iso(),
                    "status": int(status_code),
                    "words": str(words or "")[:240],
                    "connection_revision": conn_rev,
                }
            return True
    return False


def list_serving_preferences_view(*, drive_root: Any = None) -> List[Dict[str, Any]]:
    """List standing preferences with stale ``observed_refusal`` entries filtered against live revisions."""
    from ouroboros.route_health import live_connection_revision_key

    rows = list_serving_preferences(drive_root=drive_root)
    out: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if "observed_refusal" in item:
            route_key = str(item.get("route") or "")
            rev = live_connection_revision_key(route_key)
            if not is_standing_refused(item, rev, route_key=route_key):
                item.pop("observed_refusal", None)
        out.append(item)
    return out


# The work layer: one work's own serving options per exact route (switch_model route_scope="work").

_LEGACY_WORK_KEYS = ("active_route_options", "active_route_options_route", "active_route_options_by")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class WorkRouteChoice:
    """One work's serving options for one exact route, kept as canonical JSON so no holder can change them:
    ``options`` (``{}`` opts out of mind's standing layer only, never Settings, owner words or pins), who set them
    (``by``: ``owner_words`` or ``mind``) and, for owner words, the verified basis they cite. A record that never
    carried a basis (a legacy checkpoint) restores none: no citation is invented."""

    options_json: str = "{}"
    by: str = "mind"
    basis_json: str = ""

    @property
    def options(self) -> Dict[str, Any]:
        return json.loads(self.options_json)

    @property
    def basis(self) -> Optional[Dict[str, Any]]:
        return json.loads(self.basis_json) if self.basis_json else None


@dataclass(frozen=True)
class WorkRouteOptions:
    """A work's serving options per exact ``(connection, model)`` route (``canonical_route_key``), the one owner
    of the work layer (``ToolContext.work_route_options``). Every change replaces the whole value, so a copied
    context shares nothing mutable and a switch X -> Y -> X keeps X's options and their citation; ``record`` is
    its checkpoint form (``owner_wait``) and ``restore_work_route_options`` its reader."""

    entries: Tuple[Tuple[str, WorkRouteChoice], ...] = ()

    def choice(self, route: str) -> Optional[WorkRouteChoice]:
        key = canonical_route_key(route)
        return next((choice for owned, choice in self.entries if owned == key), None) if key else None

    def replaced(self, route: str, options: Mapping[str, Any], *, by: str = "mind",
                 basis: Optional[Mapping[str, Any]] = None) -> "WorkRouteOptions":
        key = canonical_route_key(route)
        if not key:
            raise ValueError("work route options belong to an exact route")
        choice = WorkRouteChoice(_canonical_json(dict(options)), "owner_words" if by == "owner_words" else "mind",
                                 _canonical_json(dict(basis)) if basis and by == "owner_words" else "")
        return WorkRouteOptions(tuple(sorted({**dict(self.entries), key: choice}.items())))

    def record(self) -> Dict[str, Any]:
        return {route: {"options": choice.options, "by": choice.by,
                        **({"basis": choice.basis} if choice.basis_json else {})}
                for route, choice in self.entries}


def restore_work_route_options(record: Any, legacy: Optional[Mapping[str, Any]] = None) -> Optional[WorkRouteOptions]:
    """A checkpoint's work layer: its ``record`` (``WorkRouteOptions.record``), else the legacy single slot
    (``_LEGACY_WORK_KEYS``) under its own route. A slot without a route names no route and is not restored;
    an unreadable entry is dropped, never widened."""
    state = WorkRouteOptions()
    if isinstance(record, Mapping):
        for route, entry in record.items():
            if isinstance(entry, Mapping) and isinstance(entry.get("options"), Mapping) and canonical_route_key(route):
                basis = entry.get("basis") if isinstance(entry.get("basis"), Mapping) else None
                state = state.replaced(route, entry["options"], by=str(entry.get("by") or "mind"), basis=basis)
        return state if state.entries else None
    legacy = legacy or {}
    options, route = legacy.get(_LEGACY_WORK_KEYS[0]), str(legacy.get(_LEGACY_WORK_KEYS[1]) or "")
    if isinstance(options, Mapping) and canonical_route_key(route):
        return state.replaced(route, options, by=str(legacy.get(_LEGACY_WORK_KEYS[2]) or "mind"))
    return None


def work_route_state(ctx: Any) -> WorkRouteOptions:
    """This work's effective work layer: its own choices over the options its parent attached at the start
    (``configured_subagent.route_options`` for their ``route_options_route``; ``{}`` there is an opt-out too)."""
    own = getattr(ctx, "work_route_options", None)
    state = own if isinstance(own, WorkRouteOptions) else WorkRouteOptions()
    meta = getattr(ctx, "task_metadata", None)
    configured = meta.get("configured_subagent") if isinstance(meta, Mapping) else None
    if isinstance(configured, Mapping) and isinstance(configured.get("route_options"), Mapping):
        route = str(configured.get("route_options_route") or "")
        if canonical_route_key(route) and state.choice(route) is None:
            state = state.replaced(route, configured["route_options"])
    return state


def set_work_route_choice(ctx: Any, route: str, options: Mapping[str, Any], *, by: str = "mind",
                          basis: Optional[Mapping[str, Any]] = None) -> WorkRouteChoice:
    """Record this work's own options for ``route``, replacing only that route's entry."""
    own = getattr(ctx, "work_route_options", None)
    state = (own if isinstance(own, WorkRouteOptions) else WorkRouteOptions()).replaced(
        route, options, by=by, basis=basis)
    ctx.work_route_options = state
    key = canonical_route_key(route)
    if key and isinstance(options, Mapping):
        opts_json = _canonical_json(dict(options))
        with _LOCK:
            for k in [entry for entry in _WORK_REFUSALS if entry[0] == key and entry[1] == opts_json]:
                _WORK_REFUSALS.pop(k, None)
    return state.choice(route)


def work_route_checkpoint(ctx: Any) -> Optional[Dict[str, Any]]:
    """The checkpoint form of this work's own layer (``owner_wait``): its record, or None when it set nothing."""
    own = getattr(ctx, "work_route_options", None)
    return own.record() if isinstance(own, WorkRouteOptions) and own.entries else None


def restore_work_route_checkpoint(ctx: Any, route: Mapping[str, Any]) -> Dict[str, Any]:
    """Restore the work layer from a checkpoint's ``route`` block (its record, or a pre-#4951 single slot) and
    return the block's other keys. A block carrying neither leaves the context's own layer untouched."""
    if "work_route_options" in route or any(key in route for key in _LEGACY_WORK_KEYS):
        ctx.work_route_options = restore_work_route_options(
            route.get("work_route_options"), {key: route.get(key) for key in _LEGACY_WORK_KEYS})
    return {key: value for key, value in route.items() if key != "work_route_options" and key not in _LEGACY_WORK_KEYS}


def route_preferences_view(drive_root: Any = None) -> Dict[str, Any]:
    """What Costs shows of the store: its rows or, beside an empty list, why they cannot be read. Nothing goes through
    OpenRouter then, and that card is where my human starts them anew."""
    try:
        return {"route_preferences": list_serving_preferences_view(drive_root=drive_root)}
    except Exception as exc:
        log.debug("Provider preferences unreadable for Costs", exc_info=True)
        return {"route_preferences": [], "route_preferences_error": str(exc)}
