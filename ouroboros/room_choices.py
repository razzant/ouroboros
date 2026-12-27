"""Room model grammar, batch selection and the exact before/after facts of a room edit.

A model name alone loses the lane, the binding of a copy, and the ordinary route beneath Rules.
A generation distinguishes a later personal choice even if all those facts end up the same.
The registry and the actual writes stay with composer_cognition.
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping


# A room follows Main (its owner's choice, and a row without one) or has one route; a reference is never a pin.
MAIN_REFERENCE = {"kind": "main"}
MODEL_CHOICE_KINDS = ("main", "model", "rules")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def normalize_model_choice(raw: Any, *, strict_rules: bool = False) -> dict:
    """The canonical room choice; ``ValueError`` names what is wrong. Empty is Main's reference.

    A route is checked against the one route grammar only: the catalog suggests, it never admits, so an
    unknown or unlisted model stays the owner's choice, and a route Settings holds for Main, however long,
    is the same route in a room that begins on it and in the leads it gives. Locality is its own field (a
    `` (local)`` label becomes it, except where the choice states the network lane: a network id may itself end
    so, ``parse_model_route``); a subscription route is never local."""
    if raw is None or raw == "":
        return dict(MAIN_REFERENCE)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise ValueError("The model choice must be a JSON object") from None
    if not isinstance(raw, Mapping):
        raise ValueError("The model choice must be an object with a kind")
    kind = raw.get("kind")
    if kind == "main":
        return {"kind": kind}
    if kind == "rules":
        fallback = raw.get("fallback", MAIN_REFERENCE)
        if strict_rules and (not isinstance(fallback, Mapping) or fallback.get("kind") not in ("main", "model")
                             or type(raw.get("fallback_copied", False)) is not bool):
            raise ValueError("Rules need a valid ordinary model choice")
        if isinstance(fallback, Mapping) and fallback.get("kind") == "model":
            return {"kind": kind, "fallback": normalize_model_choice(fallback),
                    **({"fallback_copied": True} if raw.get("fallback_copied") is True else {})}
        return {"kind": kind, "fallback": dict(MAIN_REFERENCE)}
    if kind != "model":
        raise ValueError("The model choice kind must be main, model or rules")
    from ouroboros.provider_models import parse_claudexor_model, parse_model_route

    model, use_local = raw.get("model"), raw.get("use_local", False)
    if not isinstance(model, str) or not model.strip() or _CONTROL.search(model):
        raise ValueError("A chosen model is a route of printable characters")
    if not isinstance(use_local, bool):
        raise ValueError("use_local must be true or false")
    # Only a stated network lane is passed on: on a stated local one the parser names any text local, which would
    # skip the refusal of a local subscription below. A removed label leaves the route it labelled, read as written.
    parts = parse_model_route(model, use_local=False if raw.get("use_local") is False else None)
    if parts.local:
        model, use_local = parts.model.strip(), True
        parts = parse_model_route(model, use_local=False)
    elif not parts.valid or not parts.model.strip():
        raise ValueError(f"{model.strip()!r} is not a model route")
    model = model.strip()
    if parts.kind == "claudexor":
        parse_claudexor_model(model)
        if use_local:
            raise ValueError("A subscription model never runs on the local lane")
    return {"kind": "model", "model": model, "use_local": use_local}


def _room_choice_matches(previous: Mapping[str, Any], match_model: str) -> bool:
    """Filter a concrete route by lane, connection or model. Only the saved lane establishes locality."""
    from ouroboros.provider_models import BUILTIN_CONNECTION, ROUTE_KINDS, parse_model_route

    if previous.get("kind") != "model":
        return False
    needle = match_model.strip()
    if not needle:
        return True
    model, local = previous["model"], previous.get("use_local") is True
    head, sep, rest = needle.partition("::")
    rest = rest.strip()
    if head.lower() == "local":
        return local and (not rest or model == rest or model.startswith(rest if rest.endswith("/") else rest + "/"))
    kind, at, name = head.partition("@")
    # A named network route can itself end in the label. Reserve an unqualified label
    # for the local lane; local:: can also spell a local id that looks like a route.
    if needle.endswith(" (local)") and not (sep and kind.lower() in ROUTE_KINDS):
        return local and needle == f"{model} (local)"
    if local:
        return False
    if needle == model:
        return True
    parsed = parse_model_route(model, use_local=False)
    if not parsed.valid:
        return False
    if kind.lower() in ROUTE_KINDS:
        if parsed.kind != kind.lower():
            return False
        if not sep and not at:  # a provider alone spans all of its connections
            return True
        connection = "" if name.lower() == BUILTIN_CONNECTION else name
        if (at and not name) or parsed.connection != connection:
            return False
        if not rest:
            return True
        if rest.endswith(("/", "=", ":")):
            return parsed.model.startswith(rest)
        return parsed.model == rest or parsed.model.startswith((rest + "/", rest + "="))
    if sep or at or "/" not in needle:
        return False
    # An unqualified family is on the default connection of a bare route.
    bare = parse_model_route(needle, use_local=False)
    return (parsed.kind == bare.kind and not parsed.connection
            and (parsed.model == needle or parsed.model.startswith(needle if needle.endswith("/") else needle + "/")))


def choice_label(choice: Mapping[str, Any]) -> str:
    if choice["kind"] != "model":
        return choice["kind"]
    return choice["model"] + (" (local)" if choice["use_local"] else "")


class UnreadableRoomChoices(ValueError):
    """A broken saved choice or registry prevents publication, whatever the caller sent."""


class RoomProfileChanged(ValueError):
    """A receipt needs the data profile that issued it, even if all its ids still exist."""


def generation(row: Mapping[str, Any]) -> int:
    value = row.get("choice_generation", 0)
    if type(value) is not int or value < 0:
        raise ValueError("Invalid room choice generation")
    return value


def advance_generation(row: dict) -> None:
    try:
        row["choice_generation"] = generation(row) + 1
    except ValueError as exc:
        raise UnreadableRoomChoices(str(exc)) from exc


def active(row: dict, *, wildcard: bool = False) -> bool:
    """After registry-wide reservation checks, validate routing only for potential targets."""
    from ouroboros.project_registry_recovery import PROJECT_ACTIVE, PROJECT_DELETING, PROJECT_TOMBSTONED, routing_row

    lifecycle = row.get("lifecycle", PROJECT_ACTIVE)
    if lifecycle in (PROJECT_DELETING, PROJECT_TOMBSTONED):
        return False
    if wildcard and "closed" in row and lifecycle == PROJECT_ACTIVE:
        return True  # Count the closure. An unknown lifecycle must still reach routing_row.
    try:
        return routing_row(row)["lifecycle"] == PROJECT_ACTIVE
    except ValueError as exc:
        raise UnreadableRoomChoices(str(exc)) from exc


def processing_is_copy(row: Mapping[str, Any]) -> bool:
    """Older writers could clear a tier or choose Ultrafast without knowing about the ordinary seed marker."""
    from ouroboros.model_slots import PROCESSING_PREFERENCES

    return row.get("processing_choice_copied") is True and row.get("processing_choice") in PROCESSING_PREFERENCES


def snapshot(row: Mapping[str, Any], choice: dict | None = None) -> dict:
    """Strict saved facts, never a display fallback for an unreadable choice. Legacy rows start at zero."""
    from ouroboros.model_slots import CALL_TIERS

    tier = row.get("processing_choice", "")
    flags = ("processing_choice_copied", "model_choice_copied", "processing_choice_cleared")
    if tier not in ("", *CALL_TIERS) or any(type(row.get(key, False)) is not bool for key in flags):
        raise ValueError("Invalid saved room choices")
    return {"model_choice": choice or normalize_model_choice(row.get("model_choice"), strict_rules=True),
            "model_choice_copied": row.get("model_choice_copied", False), "processing_choice": tier,
            "processing_choice_copied": processing_is_copy(row), "choice_generation": generation(row)}


def saved_snapshot(row: Mapping[str, Any], choice: dict | None = None) -> dict:
    try:
        return snapshot(row, choice)
    except ValueError as exc:
        raise UnreadableRoomChoices(f"Cannot read choices for Project {row['id']!r}.") from exc


def group(groups: dict, project_id: str, **facts) -> None:
    """Keep all affected ids, with one copy of shared facts, in encounter order."""
    key = json.dumps(facts, sort_keys=True, separators=(",", ":"))
    if key not in groups:
        groups[key] = {"project_ids": [], **facts}
    groups[key]["project_ids"].append(project_id)


def select(rows: list[dict], project_ids: Any, match_model: str, *, read: bool = False) -> tuple[list, dict]:
    """A wildcard covers open active rooms. Only a targeted read may include a closed one here."""
    skipped = {"archived_skipped_count": 0, "closed_skipped_count": 0,
               "following_main_skipped_count": 0, "rules_skipped_count": 0}
    wildcard = project_ids == "*"
    if not wildcard:
        if not isinstance(project_ids, (list, tuple)) or not project_ids:
            raise ValueError("project_id must be a room id, a non-empty list of room ids, or '*'.")
        if any(not isinstance(pid, str) or not pid.strip() for pid in project_ids):
            raise ValueError("Each project_id entry must be a non-empty string.")
        by_id = {row["id"]: row for row in rows}
        rows = []
        for pid in dict.fromkeys(project_ids if read else (pid.strip() for pid in project_ids)):
            if pid not in by_id:
                raise ValueError(f"Project {pid!r} is unavailable")
            rows.append(by_id[pid])
    matched = []
    for row in rows:
        inactive = not active(row, wildcard=wildcard)
        if inactive or ("closed" in row and (wildcard or not read)):
            if not wildcard:
                reason = "unavailable" if inactive else "closed"
                raise ValueError(f"Project {row['id']!r} is {reason}")
            skipped["archived_skipped_count" if inactive else "closed_skipped_count"] += 1
            continue
        try:
            choice = normalize_model_choice(row.get("model_choice"), strict_rules=True)
        except ValueError as exc:
            raise UnreadableRoomChoices(f"Cannot read the model for Project {row['id']!r}.") from exc
        if match_model and not _room_choice_matches(choice, match_model):
            if choice["kind"] == "main":
                skipped["following_main_skipped_count"] += 1
            elif choice["kind"] == "rules":
                skipped["rules_skipped_count"] += 1
            continue
        matched.append((row, saved_snapshot(row, choice)))
    return matched, skipped


def processing_targets(body: dict, profile_scope: str) -> dict[str, tuple[dict, str, bool]]:
    """Validate the entire write before comparing any row. An incomplete expected choice is never a wildcard."""
    from ouroboros.model_slots import PROCESSING_PREFERENCES
    from ouroboros.project_facts import explicit_project_id_ok

    restore = body["action"] == "restore"
    if not body.get("rooms") or ("processing" in body) == restore or "project_ids" in body or "match_model" in body:
        raise ValueError("Name rooms with their expected choices and supply processing only for set.")
    targets = {}
    for entry in body["rooms"]:
        if entry.get("profile_scope") != profile_scope:
            raise RoomProfileChanged("The room choices belong to another data profile.")
        expected = entry["expected"]
        if expected != snapshot(expected):
            raise ValueError("Supply the complete model, lane, tier, copied flags and generation as read.")
        if not entry["project_ids"] or ("previous" in entry) != restore:
            raise ValueError("Name room ids once each and supply previous only for restore.")
        tier, copied = ((entry["previous"]["processing_choice"], entry["previous"]["processing_choice_copied"])
                        if restore else (body["processing"], False))
        if tier not in ("", *PROCESSING_PREFERENCES) or type(copied) is not bool or (not tier and copied):
            raise ValueError("Use an ordinary tier or Default. Default cannot be a copy.")
        for pid in entry["project_ids"]:
            if not explicit_project_id_ok(pid) or pid in targets:
                raise ValueError("Each room needs one exact project id, without repeats.")
            targets[pid] = (expected, tier, copied)
    return targets
