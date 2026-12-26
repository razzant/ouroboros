"""The managed engine's run-scope index (``daemon/run-scopes.json``), read for Panic: its shape, and the markers, groups
and captured pids it names. Reads one file, signals nothing (``process_scope`` does)."""

from __future__ import annotations

import datetime as _dt
import json
import pathlib
from typing import Any, Dict, Iterable, List, Mapping, Tuple

from ouroboros.process_census import is_scope_name, lstart_text

# The managed engine's durable scope index, under the installation's OWN Claudexor home
# (``claudexor_daemon.owned_config_dir()``: ``<data>/claudexor``), never another root.
ENGINE_RUN_SCOPES_FILE = pathlib.Path("daemon") / "run-scopes.json"
ENGINE_RUN_SCOPES_SCHEMA = 1
# Only these index states let a Panic pass complete; unreadable, invalid or a newer schema
# keeps the pending record while every row that was read is still acted on.
_INDEX_COMPLETE_STATUSES = ("absent", "read")


def engine_run_scopes_path(data_dir: Any) -> pathlib.Path:
    from ouroboros.claudexor_daemon import _OWNED_DIR_NAME

    return pathlib.Path(data_dir) / _OWNED_DIR_NAME / ENGINE_RUN_SCOPES_FILE


def engine_scope_index(data_dir: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The managed engine's durable run-scope index (``daemon/run-scopes.json``,
    ``schema_version`` 1): per entry ``run_id``, ``marker``, ``state``, ``opened_at`` (ISO
    time: the members' age floor while no lstart birth exists), ``scope_start`` (lstart or
    null), ``root_groups[{pgid, leader_pid, leader_birth | null}]``, ``captured[{pid, pgid,
    birth}]``, births as C-locale ``ps -o lstart=`` text. Returns ``(valid entries, disclosure)``: a
    missing, unreadable (I/O, torn JSON, not an object) or newer-schema file yields no
    entries and a typed status; a schema-1 file without a top-level ``entries`` list is
    ``invalid``; a malformed row is disclosed under ``malformed`` (status ``invalid``) while
    the well-formed rows are returned — never an empty scope read as clean, never a raise."""
    path = engine_run_scopes_path(data_dir)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return [], {"status": "absent", "path": str(path)}
    except OSError as exc:
        return [], {"status": "unreadable", "path": str(path), "error": type(exc).__name__}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return [], {"status": "unreadable", "path": str(path), "error": type(exc).__name__}
    if not isinstance(data, dict):
        return [], {"status": "unreadable", "path": str(path), "error": "not an object"}
    version = data.get("schema_version")
    if version != ENGINE_RUN_SCOPES_SCHEMA:
        return [], {"status": "unsupported_schema", "path": str(path), "schema_version": version}
    entries = data.get("entries")
    if not isinstance(entries, list):
        return [], {"status": "invalid", "path": str(path),
                    "error": "entries is not a list" if "entries" in data else "entries missing"}
    valid: List[Dict[str, Any]] = []
    malformed: List[Dict[str, Any]] = []
    for position, entry in enumerate(entries):
        defect = _entry_defect(entry)
        if defect:
            malformed.append({"index": position, "reason": defect,
                              "run_id": str(entry.get("run_id") or "") if isinstance(entry, dict) else ""})
        else:
            valid.append(entry)
    disclosure = {"status": "invalid" if malformed else "read", "path": str(path), "entries": len(valid),
                  "states": sorted({str(entry.get("state") or "") for entry in valid})}
    if malformed:
        disclosure["malformed"] = malformed
    return valid, disclosure


_ENTRY_ROWS = {"root_groups": {"pgid": (int,), "leader_pid": (int, None), "leader_birth": (str, None)},
               "captured": {"pid": (int,), "pgid": (int,), "birth": (str,)}}


def _entry_defect(entry: Any) -> str:
    """Why ``entry`` falls outside the schema-1 contract (``""`` when it fits): a
    grammar-shaped ``marker``; ``scope_start`` a string or null; ``root_groups`` and
    ``captured`` lists of objects with integer pids/pgids, string births and a string or
    null ``leader_birth`` (null keeps the entry's floor: ``scope_start``, else
    ``opened_at``); the optional ``leader_identity`` is ignored."""
    if not isinstance(entry, dict):
        return "entry is not an object"
    if not is_scope_name(str(entry.get("marker") or "")):
        return "marker outside the grammar"
    if entry.get("scope_start") is not None and not isinstance(entry["scope_start"], str):
        return "scope_start is not a string"
    for key, shape in _ENTRY_ROWS.items():
        rows = entry.get(key)
        if rows is None:
            continue
        if not isinstance(rows, list):
            return f"{key} is not a list"
        for row in rows:
            if not isinstance(row, dict):
                return f"{key} row is not an object"
            for name, kinds in shape.items():
                value = row.get(name)
                if (value is None and None in kinds) or (str in kinds and isinstance(value, str)) or (
                        int in kinds and isinstance(value, int) and not isinstance(value, bool)):
                    continue
                return f"{key}.{name} malformed"
    return ""


def _engine_scope_targets(entries: Iterable[Mapping[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(markers, groups, captured)`` the engine recorded: every entry's marker through
    the census; its root groups and the groups its captured pids lead (a captured pid
    that is its own group id vouches for that group's leader birth) under rule 2; and
    each captured pid by its recorded birth. A null ``leader_birth`` stays empty — the
    host cannot verify a live ``pid == pgid`` for it, so rule 2 skips that group — while
    the entry's ``scope_start``, else its ISO ``opened_at`` in lstart form (the engine's
    contract: the floor while no lstart birth exists), rides as the group's ``floor``, an
    age bound for the members a leaderless group still holds."""
    markers: List[str] = []
    groups: List[Dict[str, Any]] = []
    captured: List[Dict[str, Any]] = []
    for entry in entries:
        marker = str(entry.get("marker") or "")
        if is_scope_name(marker):
            markers.append(marker)
        floor = str(entry.get("scope_start") or "") or _iso_floor(entry.get("opened_at"))
        for group in entry.get("root_groups") or []:
            if isinstance(group, dict) and int(group.get("pgid") or 0) > 1:
                groups.append({"pgid": int(group["pgid"]), "leader_pid": int(group.get("leader_pid") or 0),
                               "leader_birth": str(group.get("leader_birth") or ""), "floor": floor})
        leaders = {int(item.get("pid") or 0): str(item.get("birth") or "")
                   for item in entry.get("captured") or [] if isinstance(item, dict)}
        for item in entry.get("captured") or []:
            if not isinstance(item, dict):
                continue
            pid, pgid, birth = int(item.get("pid") or 0), int(item.get("pgid") or 0), str(item.get("birth") or "")
            if pid > 1 and birth:
                captured.append({"pid": pid, "birth": birth})
            if pgid > 1 and all(group["pgid"] != pgid for group in groups):
                groups.append({"pgid": pgid, "leader_pid": pgid, "leader_birth": leaders.get(pgid, ""), "floor": floor})
    return markers, groups, captured


def _iso_floor(opened_at: Any) -> str:
    """An entry's ISO ``opened_at`` as the lstart text the membership floor compares (whole
    seconds; a naive time is UTC); ``""`` when absent or not ISO 8601. An instant the birth zone
    cannot spell keeps its ISO text: recorded, unreadable, so its group stays owed."""
    text = str(opened_at or "").strip()
    try:
        when = _dt.datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        return ""
    if when.tzinfo is None:
        when = when.replace(tzinfo=_dt.timezone.utc)
    return lstart_text(when.timestamp()) or text
