"""Pure reversible project closure transitions and list selection.

Closure is the mind's or owner's recorded decision, separate from routing lifecycle.
The registry owns persistence; this module reads no storage and imports no writer.
"""
from __future__ import annotations


def apply_closed(project: dict, value: dict | None) -> bool:
    """Compare and apply once; repeated closure preserves the first decision, lifecycle unchanged. A mind's close
    also names the delivery of the System notice it posts in the room (``delivery``), whose row the record then holds
    (``memory_sealing.closure_notices``); reopening removes it with the record. An actual close also counts itself
    (``return_epoch``)."""
    if value is None:
        existed = "closed" in project
        if existed:
            project.setdefault("closures", 1)  # a room closed before closures were counted: its close counts now
        project.pop("closed", None)
        return existed
    keys = set(value) if isinstance(value, dict) else set()
    if (not {"at", "by", "note"} <= keys <= {"at", "by", "note", "delivery"}
            or any(not isinstance(value[key], str) for key in keys)
            or not value["at"].strip() or not value["by"].strip() or not value.get("delivery", "-").strip()):
        raise ValueError("closed must be None or {at, by, note[, delivery]} of strings, at/by/delivery nonempty")
    if "closed" in project:
        return False
    epoch = return_epoch(project)
    if epoch is None:
        raise ValueError("closures must be a non-negative integer")
    project["closed"], project["closures"] = dict(value), epoch + 1
    return True


def select_projects(projects, *, closed: bool | None = None, oldest_first: bool = False,
                    by: str = "last_active_at") -> list[dict]:
    """Filter before limiting; recency (``by``: activity, or the newest message) comes from the caller's
    captured room facts, then the id."""
    if closed is not None and type(closed) is not bool:
        raise ValueError("closed must be a boolean or None")
    if type(oldest_first) is not bool:
        raise ValueError("oldest_first must be a boolean")
    rows = [p for p in projects if closed is None or ("closed" in p) == closed]
    return sorted(rows, key=lambda p: (str(p.get(by) or ""), str(p.get("id") or "")), reverse=not oldest_first)


def return_epoch(project: dict) -> int | None:
    """How many closures this room has recorded (``closures``, kept on reopen; none before the first). None for a
    malformed count."""
    count = project.get("closures", 0)
    return count if type(count) is int and count >= 0 else None


def return_identity(room: dict, project_id: str, active: str) -> str | None:
    """The identity a local return address names for ``project_id`` in its reserved ``room``: its routing incarnation
    (legacy: creation) and, after a Close, its closure count, so nothing addressed before a Close is taken after the
    Reopen; routing identity itself never changes for it. ``""``: the room is proved not that open Project (another
    room's chat, a lifecycle other than ``active``, closed). None: its identity is unproved."""
    if room.get("id") != project_id or room.get("lifecycle") != active or "closed" in room:
        return ""
    base, epoch = str(room.get("routing_incarnation") or room.get("created_at") or ""), return_epoch(room)
    return None if not base or epoch is None else base + (f"#{epoch}" if epoch else "")


def closed_identity(project: dict) -> tuple | None:
    """The exact closure an admission may remove. A later close (even identical words) has a new epoch."""
    stamp = project.get("routing_incarnation") or project.get("created_at")
    epoch, closed = return_epoch(project), project.get("closed")
    return (stamp, epoch, dict(closed)) if stamp and epoch is not None and isinstance(closed, dict) else None
