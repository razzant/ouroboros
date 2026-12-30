"""Room model grammar, batch selection and the exact before/after facts of a room edit.

A model name alone loses the lane, the binding of a copy, and the ordinary route beneath Rules.
A generation distinguishes a later personal choice even if all those facts end up the same.
The registry and the actual writes stay with composer_cognition.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, NamedTuple

from ouroboros.provider_models import claudexor_engine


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


class ProcessingTarget(NamedTuple):
    """What the composer showed. Only an explicit choice can turn this into a saved binding."""
    route: list
    connection: str
    recipient: str
    token: str
    fast_connection: str

    def account_for(self, tier: str) -> str:
        return self.fast_connection if tier == "fast" else self.connection

    def binding(self, tier: str = "fast") -> dict:
        if not self.token:
            raise ValueError("The payment source is unconfirmed. Check the connection in Settings.")
        return binding(self.route, self.account_for(tier), self.recipient, tier=tier)


def _api_target(model: str) -> tuple[str, str]:
    """One coherent read for both tiers. Only ordinary Fast can use a temporary witness."""
    from ouroboros.provider_connections import processing_revision, settings_snapshot, temporary_fast_revision
    from ouroboros.route_choice import api_connection_watch_state, live_route_scope, route_settings_view, witnessed_settings_snapshot

    with live_route_scope():
        stamp = witnessed_settings_snapshot()
        if route_settings_view() is None:
            return "", ""
        account, configured = api_connection_watch_state(model, False)
        if stamp != settings_snapshot() or not (account or configured):
            return "", ""
        account = processing_revision(account)
        return account, account or temporary_fast_revision(model, stamp)


def remote_recipient(route: list, settings=None) -> str:
    """A trusted server's identity, beyond its reusable engine name."""
    engine = claudexor_engine(route[0], use_local=route[1])
    if not engine:
        return ""
    from ouroboros.remote_placement import processing_recipient

    return processing_recipient(engine, settings)


def processing_target(choice: Mapping, main=None, *, accounts: dict | None = None, settings=None) -> ProcessingTarget:
    """The ordinary destination, including the fallback under Rules. Only the token goes to the composer."""
    from ouroboros.provider_connections import api_connection_for_model
    from ouroboros.provider_models import payment_source
    from ouroboros.route_choice import following_route

    ordinary = choice.get("fallback") or choice
    route = ([ordinary["model"], ordinary["use_local"]] if ordinary["kind"] == "model"
             else list(main if main is not None else following_route("main")))
    api = api_connection_for_model(*route)
    engine = claudexor_engine(route[0], use_local=route[1])
    account = fast = recipient = ""
    if api or engine:
        if accounts is None:
            accounts = {}
        key = (api, engine)
        if key not in accounts:
            accounts[key] = _api_target(route[0]) if api else remote_recipient(route, settings)
        if api:
            account, fast = accounts[key]
        else:
            recipient = accounts[key]
    token = ""
    if payment_source(*route) and (not api or fast) and (not engine or recipient):
        text = json.dumps([choice["kind"], route, fast, recipient], separators=(",", ":"))
        token = hashlib.sha256(text.encode()).hexdigest()[:24]
    return ProcessingTarget(route, account, recipient, token, fast)


def copy_main_processing(row: dict, settings: Mapping, choice: Mapping) -> None:
    """Copy only what Main could request here, with the revision witnessed by that same reading."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY, PROCESSING_PREFERENCES, model_role_option_with_owner
    from ouroboros.route_choice import live_route_scope, route_settings_view

    model, local = choice.get("model", ""), choice.get("use_local", False)
    options = {}
    try:
        with live_route_scope():
            tier, _ = model_role_option_with_owner(MODEL_PROCESSING_PREFERENCES_KEY, "main", settings=settings,
                                                   model=model, use_local=local, options=options)
            if tier not in PROCESSING_PREFERENCES:
                return
            facts = {"processing_choice": tier, "processing_choice_copied": True}
            if tier == "fast":
                if not model:
                    return
                target = processing_target(choice, settings=settings)
                witness = "remote:" + target.recipient if target.recipient else target.fast_connection
                if not target.token or options.get("processing_connection", ("",))[0] != witness:
                    return
                if target.fast_connection:
                    # A slow creation can outlive a key change and a new Fast choice under the same name.
                    from ouroboros.provider_connections import _saved_fields
                    from ouroboros.provider_models import parse_model_route

                    route = parse_model_route(model, use_local=False)
                    if _saved_fields(settings, route) != _saved_fields(route_settings_view()[0], route):
                        return
                facts.update(target.binding())
    except ValueError:
        return
    write_processing(row, facts)


def binding(place: Any, account: Any = "", recipient: Any = "", *, tier: str = "fast") -> dict:
    """Validate a recorded place without consulting today's route. [] explicitly records a missing source."""
    from ouroboros.model_slots import valid_processing_revision
    from ouroboros.provider_connections import api_connection_for_model

    if place == [] and account == recipient == "":
        return {"processing_chosen_on": []}
    if not (isinstance(place, list) and len(place) == 2 and isinstance(place[0], str) and place[0].strip()
            and type(place[1]) is bool and isinstance(account, str)):
        raise ValueError("Invalid processing choice route")
    if (api_connection_for_model(*place) or account) and not valid_processing_revision(account, tier, place):
        raise ValueError("Invalid processing choice connection")
    if not isinstance(recipient, str) or (recipient and not claudexor_engine(place[0], use_local=place[1])):
        raise ValueError("Invalid processing recipient")
    return {"processing_chosen_on": place, **({"processing_connection": account} if account else {}),
            **({"processing_recipient": recipient} if recipient else {})}


def chat_binding(word: str) -> dict:
    """The saved Fast word is a route followed, where needed, by one API revision or server identity."""
    place = json.loads(word) if word else []
    if not isinstance(place, list) or len(place) not in (0, 2, 3):
        raise ValueError("Invalid Fast destination")
    if len(place) == 3 and isinstance(place[2], list):
        from ouroboros.provider_connections import api_connection_for_model, fast_payer, settings_snapshot, temporary_fast_revision
        from ouroboros.route_choice import live_route_scope, witnessed_settings_snapshot

        model, local, payer = place
        if not isinstance(model, str) or local is not False or not api_connection_for_model(model, local):
            raise ValueError("Invalid Fast connection")
        with live_route_scope():
            stamp = witnessed_settings_snapshot()
            if payer and payer == fast_payer(place[:2], snapshot=stamp):
                account, revision = _api_target(model)
                expected = payer[-1] if account else temporary_fast_revision(model, stamp, payer)
                if revision and revision == expected and settings_snapshot() == stamp:
                    return binding(place[:2], revision)
        return binding([])  # no authority for a new task when the payer or generation changed
    if len(place) == 3 and claudexor_engine(place[0], use_local=place[1]):
        return binding(place[:2], recipient=place[2])
    return binding(place[:2], place[2] if len(place) == 3 else "")


def processing(row: Mapping[str, Any]) -> dict:
    """Decode the registry's tier. An older writer overwrites or removes the blank sentinel on any tier pick.
    It cannot see a seed or clear Ultrafast under Rules, so those end on an unrecognised model edit too."""
    from ouroboros.model_slots import ACCELERATED_TIERS, CALL_TIERS, PROCESSING_PREFERENCES

    tier = row.get("processing_choice", "")
    extra = {}
    copied = row.get("processing_choice_copied") is True
    if row.get("processing_choice") == "" and "processing_accelerated" in row and not row.get("processing_choice_cleared"):
        saved = row["processing_accelerated"]
        if not isinstance(saved, dict) or saved.get("tier") not in ACCELERATED_TIERS:
            raise ValueError("Invalid saved acceleration")
        if "generation" in saved or copied or saved["tier"] == "ultrafast":
            if (type(saved.get("generation")) is not int or saved["generation"] != generation(row)
                    or (saved["tier"] == "fast" and not copied)):
                return {"processing_choice": "", "processing_choice_copied": False}
        tier = saved["tier"]
        extra = binding(saved.get("chosen_on"), saved.get("connection", ""), saved.get("recipient", ""), tier=tier)
    elif tier in ACCELERATED_TIERS and ("processing_chosen_on" in row or "processing_accelerated" in row):
        # An older writer replaced the tier after a binding. Its bare word has no place and cannot repeat bind.
        extra = {"processing_chosen_on": []}
    if tier not in ("", *CALL_TIERS):
        raise ValueError("Invalid saved room tier")
    return {"processing_choice": tier, "processing_choice_copied": copied and tier in PROCESSING_PREFERENCES, **extra}


def write_processing(row: dict, facts: Mapping, *, cleared: bool = False) -> None:
    """Encode a choice, seed, restore or bind. A previous Fast with no recorded place stays unconfirmed."""
    from ouroboros.model_slots import ACCELERATED_TIERS

    for key in ("processing_choice", "processing_accelerated", "processing_choice_copied", "processing_choice_cleared",
                "processing_chosen_on", "processing_connection", "processing_recipient"):
        row.pop(key, None)
    tier = facts["processing_choice"]
    if not tier:
        if cleared:
            row["processing_choice_cleared"] = True
        return
    copied = facts.get("processing_choice_copied") is True
    if copied or tier == "ultrafast":
        # Before generations (7.14.8), a model edit only removed the old key for a seed.
        # Mark the blank sentinel, never the logical Ultrafast, so such an edit revokes it.
        row["processing_choice_copied"] = True
    if tier in ACCELERATED_TIERS:
        saved = {"tier": tier, "chosen_on": facts.get("processing_chosen_on", [])}
        if account := facts.get("processing_connection"):
            saved["connection"] = account
        if recipient := facts.get("processing_recipient"):
            saved["recipient"] = recipient
        if copied or tier == "ultrafast":
            saved["generation"] = generation(row)
        row.update(processing_choice="", processing_accelerated=saved)
    else:
        row["processing_choice"] = tier


def snapshot(row: Mapping[str, Any], choice: dict | None = None) -> dict:
    """Strict saved facts, never a display fallback for an unreadable choice. Legacy rows start at zero."""
    flags = ("processing_choice_copied", "model_choice_copied", "processing_choice_cleared")
    if any(type(row.get(key, False)) is not bool for key in flags):
        raise ValueError("Invalid saved room choices")
    return {"model_choice": choice or normalize_model_choice(row.get("model_choice"), strict_rules=True),
            "model_choice_copied": row.get("model_choice_copied", False), "choice_generation": generation(row),
            **processing(row)}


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


def tier_fields(state: Mapping) -> dict:
    """The restorable portion of an exact snapshot."""
    return {key: state[key] for key in ("processing_choice", "processing_choice_copied",
                                        "processing_chosen_on", "processing_connection", "processing_recipient") if key in state}


def _checked_tier(state: Mapping) -> dict:
    from ouroboros.model_slots import ACCELERATED_TIERS, CALL_TIERS, PROCESSING_PREFERENCES

    tier, copied = state["processing_choice"], state["processing_choice_copied"]
    if tier not in ("", *CALL_TIERS) or type(copied) is not bool or (copied and tier not in PROCESSING_PREFERENCES):
        raise ValueError("Invalid tier or copied flag.")
    facts = {"processing_choice": tier, "processing_choice_copied": copied}
    if "processing_chosen_on" in state and tier in ACCELERATED_TIERS:
        facts.update(binding(state["processing_chosen_on"], state.get("processing_connection", ""),
                             state.get("processing_recipient", ""), tier=tier))
    return facts


def _bound_tier(expected: dict) -> dict:
    """Bind only a bare legacy Fast to the subscription the owner explicitly named in this receipt."""
    from ouroboros.provider_models import provider_for_model

    choice = expected["model_choice"]
    if (expected["processing_choice"] != "fast" or "processing_chosen_on" in expected or choice["kind"] != "model"
            or provider_for_model(choice["model"], use_local=choice["use_local"]) != "claudexor"
            or claudexor_engine(choice["model"], use_local=False)):
        raise ValueError("Bind requires a legacy Fast on this computer’s subscription. A server name alone cannot identify it.")
    return {**tier_fields(expected), "processing_chosen_on": [choice["model"], False]}


def batch_target(choice: dict, main, accounts: dict) -> dict:
    """A concrete pair on this computer needs no separate witness. Other reads include the live target."""
    from ouroboros.provider_connections import api_connection_for_model

    if (choice["kind"] == "model" and not api_connection_for_model(choice["model"], choice["use_local"])
            and not claudexor_engine(choice["model"], use_local=choice["use_local"])):
        return {}
    return {"processing_target": processing_target(choice, main, accounts=accounts).token}


def processing_targets(body: dict, profile_scope: str, main) -> dict:
    """Validate the whole write. A missing fact in an expected choice is never a wildcard."""
    from ouroboros.model_slots import PROCESSING_PREFERENCES
    from ouroboros.project_facts import explicit_project_id_ok

    action = body["action"]
    if not body.get("rooms") or ("processing" in body) != (action == "set") or "project_ids" in body or "match_model" in body:
        raise ValueError("Name rooms with their expected choices and supply processing only for set.")
    targets, accounts = {}, {}
    for entry in body["rooms"]:
        if entry.get("profile_scope") != profile_scope:
            raise RoomProfileChanged("The room choices belong to another data profile.")
        expected = entry["expected"]
        choice = normalize_model_choice(expected.get("model_choice"), strict_rules=True)
        if (type(expected.get("model_choice_copied")) is not bool or expected != {
                "model_choice": choice, "model_choice_copied": expected["model_choice_copied"],
                "choice_generation": generation(expected), **_checked_tier(expected)}):
            raise ValueError("Supply the complete model, lane, tier, copied flags and generation as read.")
        if not entry["project_ids"] or ("previous" in entry) != (action == "restore"):
            raise ValueError("Name room ids once each and supply previous only for restore.")
        if action == "bind":
            if set(entry) - {"profile_scope", "project_ids", "expected", "closed"}:
                raise ValueError("Bind takes only the named rooms and their original read.")
            desired = _bound_tier(expected)
        elif action == "restore":
            desired = _checked_tier(entry["previous"])
            if desired != entry["previous"] or desired["processing_choice"] == "ultrafast":
                raise ValueError("Restore only the previous ordinary tier or Default.")
        else:
            tier = body["processing"]
            if tier not in ("", *PROCESSING_PREFERENCES):
                raise ValueError("Set an ordinary tier or Default.")
            desired = {"processing_choice": tier, "processing_choice_copied": False}
            if tier == "fast":
                target = processing_target(choice, main, accounts=accounts)
                implicit = target.token if choice["kind"] == "model" and not (target.fast_connection or target.recipient) else None
                shown = entry.get("if_target", entry.get("processing_target", implicit))
                if not target.token or shown != target.token or entry.get("processing_target", shown) != shown:
                    desired = None  # a moved Main or API connection is a conflict, cancelling the entire set
                else:
                    desired.update(target.binding())
        for pid in entry["project_ids"]:
            if not explicit_project_id_ok(pid) or pid in targets:
                raise ValueError("Each room needs one exact project id, without repeats.")
            targets[pid] = (expected, desired)
    return targets


def compare_processing(project: dict | None, action: str, expected: dict, desired: dict | None) -> str:
    """Only a bind can succeed against its own after-state, with exactly the same generation."""
    if project is None or not active(project):
        return "unavailable"
    if action == "set" and "closed" in project:
        return "closed"
    current = saved_snapshot(project)
    if desired is None:
        return "changed"
    if action == "bind" and current == {**expected, **desired}:
        return "unchanged"
    if current != expected:
        return "changed"
    if current["processing_choice"] == "ultrafast":
        return "ultrafast"
    if (tier_fields(current) != desired
            or (action == "set" and not desired["processing_choice"] and not project.get("processing_choice_cleared"))):
        return "update"
    return "unchanged"
