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

import copy
import json
import os
import pathlib
import threading
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros.openrouter_routing import RouteOptionsError, canonicalize_provider_routing, validate_openrouter_route_options
from ouroboros.provider_models import parse_model_route
from ouroboros.utils import atomic_write_json, json_update_lock, utc_now_iso

SCHEMA_VERSION = 1
MAX_SERVING_PREFERENCES = 256
PREFERENCES_REL_PATH = pathlib.Path("state") / "serving_preferences.json"

_LOCK = threading.Lock()
# Stat-gated process memo: {resolved_path_str: ((st_dev, st_ino, st_mtime_ns, st_size), parsed_entries_dict)}
_MEMO: Dict[str, Tuple[Tuple[int, int, int, int], Dict[str, Dict[str, Any]]]] = {}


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
    key = str(path.resolve(strict=False))
    try:
        st = path.stat()
    except OSError:
        _MEMO.pop(key, None)
        return {}
    sig = _stat_sig(st)
    if not bypass_memo:
        cached = _MEMO.get(key)
        if cached is not None and cached[0] == sig:
            return copy.deepcopy(cached[1])
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        return {}
    entries_raw = raw.get("routes")
    if not isinstance(entries_raw, dict):
        return {}
    entries: Dict[str, Dict[str, Any]] = {}
    for route_key, entry in entries_raw.items():
        if isinstance(route_key, str) and isinstance(entry, dict) and isinstance(entry.get("options"), dict):
            entries[route_key] = copy.deepcopy(entry)
    _MEMO[key] = (sig, copy.deepcopy(entries))
    return entries


def _write_store_unlocked(path: pathlib.Path, entries: Dict[str, Dict[str, Any]]) -> None:
    # Enforce bounded cap: evict oldest updated_at entries if over MAX_SERVING_PREFERENCES.
    if len(entries) > MAX_SERVING_PREFERENCES:
        ordered = sorted(
            entries.items(),
            key=lambda item: str(item[1].get("updated_at") or ""),
            reverse=True,
        )[:MAX_SERVING_PREFERENCES]
        entries = dict(ordered)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": SCHEMA_VERSION, "routes": entries}
    atomic_write_json(path, payload, trailing_newline=True)
    key = str(path.resolve(strict=False))
    try:
        _MEMO[key] = (_stat_sig(path.stat()), copy.deepcopy(entries))
    except OSError:
        _MEMO.pop(key, None)


def _settings_digest_pinned() -> bool:
    """Under ``OUROBOROS_SETTINGS_SHA256`` (pinned benchmark/isolated run), standing writes refuse."""
    return bool(str(os.environ.get("OUROBOROS_SETTINGS_SHA256") or "").strip())


def list_serving_preferences(drive_root: Any = None) -> List[Dict[str, Any]]:
    """List all saved standing per-route serving preferences (sorted by route key)."""
    path = preferences_path(drive_root)
    with _LOCK:
        entries = _read_store_unlocked(path)
    rows: List[Dict[str, Any]] = []
    for route_key in sorted(entries):
        entry = entries[route_key]
        rows.append({"route": route_key, **copy.deepcopy(entry)})
    return rows


def get_serving_preference(route: str, drive_root: Any = None) -> Optional[Dict[str, Any]]:
    """Read one saved standing preference entry for exact ``(connection, model)`` route, or ``None``."""
    route_key = canonical_route_key(route)
    if not route_key:
        return None
    path = preferences_path(drive_root)
    with _LOCK:
        entries = _read_store_unlocked(path)
    entry = entries.get(route_key)
    return {"route": route_key, **copy.deepcopy(entry)} if entry else None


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
        if (
            enforce_owner_protection
            and isinstance(previous, dict)
            and previous.get("by") == "owner_words"
            and by_norm != "owner_words"
        ):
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
    return {"route": route_key, **copy.deepcopy(record)}


def clear_serving_preference(
    route: str = "",
    *,
    allow_owner_clear: bool = True,
    drive_root: Any = None,
) -> Dict[str, Any]:
    """Remove one route's standing preference (or all when ``route == ''``). Returns removed snapshot."""
    if _settings_digest_pinned():
        raise RouteOptionsError(
            "settings_pinned",
            "Standing route preference writes are disabled while OUROBOROS_SETTINGS_SHA256 pins this run.",
        )
    path = preferences_path(drive_root)
    route_key = canonical_route_key(route) if route else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, json_update_lock(path):
        entries = _read_store_unlocked(path, bypass_memo=True)
        if not route_key:
            if not allow_owner_clear and any(e.get("by") == "owner_words" for e in entries.values()):
                raise RouteOptionsError(
                    "owner_words_protected",
                    "Cannot clear owner_words standing preferences without owner authority.",
                )
            removed_count = len(entries)
            if entries:
                _write_store_unlocked(path, {})
            return {"cleared": True, "route": "*", "removed_count": removed_count}
        existing = entries.get(route_key)
        if (
            not allow_owner_clear
            and isinstance(existing, dict)
            and existing.get("by") == "owner_words"
        ):
            raise RouteOptionsError(
                "owner_words_protected",
                f"Standing preference on '{route_key}' was set from owner_words; "
                "cite owner_words to replace or clear it, or let your human clear it in Costs -> Provider preferences.",
            )
        removed = entries.pop(route_key, None)
        if removed is not None:
            _write_store_unlocked(path, entries)
        return {
            "cleared": removed is not None,
            "route": route_key,
            **({"previous": copy.deepcopy(removed)} if removed is not None else {}),
        }


def resolve_standing_layers(route: str, drive_root: Any = None) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return ``(owner_words_options, mind_standing_options)`` for ``route`` from the standing store."""
    entry = get_serving_preference(route, drive_root=drive_root)
    if not entry:
        return None, None
    opts = entry.get("options")
    if not isinstance(opts, dict) or not opts:
        return None, None
    if entry.get("by") == "owner_words":
        return copy.deepcopy(opts), None
    return None, copy.deepcopy(opts)
