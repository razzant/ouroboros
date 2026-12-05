"""Per-engine startup policy for new ordinary remote agent sessions (``OUROBOROS_ENGINE_SESSION_POLICIES``).

Stored as a sibling setting beside ``OUROBOROS_ENGINE_CONNECTIONS`` (like ``OUROBOROS_ENGINE_TRUST``) so an older
Ouroboros body that validates connection rows strictly still reads every saved engine and safely defaults to the short
renewable leash.

Every remote helper session still carries an explicit finite server-enforced deadline (``run-deadline/1``):

- Default (absent or ``stop``): the existing short renewable leash (``PERIOD_SEC`` = 15 min, renewed while this
  computer is awake).
- Opt-in (``finish_until`` with ``duration_sec`` in ``[1800, 86400]`` and exact grant ``subject`` naming
  ``{ssh_host, engine_home, store, principal}``): new ordinary fresh non-continuation delegate sessions on that exact
  trusted engine request ``finish_until = now + duration_sec`` elapsed from launch, clamped to the invocation's
  original authority time bound (``bound_at``) when present, and frozen into the permission record before staging.
  The extended policy is promoted to confirmed only once the engine's own deadline snapshot proves it. Any missing,
  unbound, unreadable, or mismatched grant subject fails closed to the short default leash.

An unreadable top-level value fails closed to ``stop``; inside a valid JSON object, each engine entry is validated
independently so one malformed sibling entry fails closed for that engine without breaking other valid entries.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

SESSION_POLICIES_KEY = "OUROBOROS_ENGINE_SESSION_POLICIES"
POLICY_STOP = "stop"
POLICY_FINISH = "finish_until"
FINISH_DURATION_MIN_SEC = 1800  # 30 minutes (strictly longer than PERIOD_SEC = 900)
FINISH_DURATION_MAX_SEC = 86400  # 24 hours: finite, honest bound; never an unlimited giant deadline
DEFAULT_STARTUP_POLICY: Dict[str, Any] = {"policy": POLICY_STOP, "duration_sec": None}

_CONNECTION_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
_RESERVED_NAMES = frozenset({"default", "local"})
_ENTRY_KEYS = frozenset({"policy", "duration_sec", "subject"})
SUBJECT_KEYS = frozenset({"ssh_host", "engine_home", "store", "principal"})


def _valid_duration(value: Any) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)
            and FINISH_DURATION_MIN_SEC <= value <= FINISH_DURATION_MAX_SEC)


def normalize_subject(raw: Any) -> Optional[Dict[str, str]]:
    """Exact grant subject ``{ssh_host, engine_home, store, principal}``, or ``None`` if incomplete or invalid."""
    from ouroboros.remote_engines import _DESTINATION, _STORE_MAX, remote_path_error

    if not isinstance(raw, Mapping) or set(raw) != SUBJECT_KEYS:
        return None
    ssh_host = raw.get("ssh_host")
    engine_home = raw.get("engine_home")
    store = raw.get("store")
    principal = raw.get("principal")
    if not isinstance(ssh_host, str) or not _DESTINATION.fullmatch(ssh_host):
        return None
    if remote_path_error(engine_home, home_ok=True):
        return None
    for part in (store, principal):
        if (not isinstance(part, str) or not part or len(part) > _STORE_MAX
                or any(ord(ch) < 33 or ord(ch) == 127 for ch in part)):
            return None
    return {"ssh_host": ssh_host, "engine_home": engine_home, "store": store, "principal": principal}


def subject_for_row(row: Optional[Mapping[str, Any]],
                    trust_map: Optional[Mapping[str, Mapping[str, str]]] = None) -> Optional[Dict[str, str]]:
    """Trusted recipient subject for an engine connection row, or ``None`` when untrusted or incomplete."""
    from ouroboros.remote_engines import DEFAULT_ENGINE_HOME

    if not isinstance(row, Mapping) or row.get("trusted") is not True:
        return None
    if trust_map is not None:
        pair = trust_map.get(str(row.get("name") or ""))
        if not isinstance(pair, Mapping):
            return None
        store, principal = pair.get("store"), pair.get("principal")
    else:
        store, principal = row.get("trusted_store"), row.get("trusted_principal")
    return normalize_subject({
        "ssh_host": row.get("ssh_host"),
        "engine_home": row.get("engine_home") or DEFAULT_ENGINE_HOME,
        "store": store,
        "principal": principal,
    })


def subject_for_ref(ref: Any) -> Optional[Dict[str, str]]:
    """Exact recipient subject for a live remote ``engine_ref``; never fills missing fields from defaults."""
    if not isinstance(ref, Mapping) or ref.get("kind") != "remote" or not str(ref.get("connection") or ""):
        return None
    return normalize_subject({
        "ssh_host": ref.get("ssh_host"),
        "engine_home": ref.get("engine_home"),
        "store": ref.get("store"),
        "principal": ref.get("principal"),
    })


def _parse_object(raw: Any) -> Tuple[Optional[dict], str]:
    key = SESSION_POLICIES_KEY
    if raw is None or raw == "":
        return {}, ""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None, f"{key} must be a JSON object {{engine: {{policy, duration_sec, subject}}}}."
    if not isinstance(raw, dict):
        return None, f"{key} must be an object {{engine: {{policy, duration_sec, subject}}}}."
    return raw, ""


def _validate_entry(name: Any, entry: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    """Validate one engine entry. Returns ``(normalized_or_None_for_stop, error)``."""
    key = SESSION_POLICIES_KEY
    if not isinstance(name, str) or not _CONNECTION_NAME.fullmatch(name) or name in _RESERVED_NAMES:
        return None, f"{key}: {name!r} is not an engine connection name."
    if not isinstance(entry, dict):
        return None, f"{key}[{name!r}] must be an object with policy."
    unknown = sorted(set(entry) - _ENTRY_KEYS)
    if unknown:
        return None, f"{key}[{name!r}]: unknown field(s) {', '.join(unknown)}."
    policy = entry.get("policy")
    if policy == POLICY_STOP:
        if entry.get("duration_sec") is not None or entry.get("subject") is not None:
            return None, f"{key}[{name!r}]: duration_sec and subject are used only with policy 'finish_until'."
        return None, ""
    if policy == POLICY_FINISH:
        duration = entry.get("duration_sec")
        if not _valid_duration(duration):
            return None, (f"{key}[{name!r}]: duration_sec must be whole seconds from "
                          f"{FINISH_DURATION_MIN_SEC} to {FINISH_DURATION_MAX_SEC} (30 min to 24 hours).")
        subject = normalize_subject(entry.get("subject"))
        if subject is None:
            return None, (f"{key}[{name!r}]: subject must name the trusted engine's ssh_host, engine_home, "
                          "store and principal.")
        return {"policy": POLICY_FINISH, "duration_sec": int(duration), "subject": subject}, ""
    return None, f"{key}[{name!r}]: policy must be 'stop' or 'finish_until'."


def normalize_engine_session_policies(raw: Any) -> Tuple[Dict[str, Dict[str, Any]], str, str]:
    """Strict ``(mapping, canonical_text, error)`` of ``OUROBOROS_ENGINE_SESSION_POLICIES``.

    Default ``stop`` entries are omitted from the canonical map so ``{}`` means every engine uses the short leash.
    """
    parsed, error = _parse_object(raw)
    if parsed is None:
        return {}, "{}", error
    out: Dict[str, Dict[str, Any]] = {}
    for name, entry in parsed.items():
        normalized, err = _validate_entry(name, entry)
        if err:
            return {}, "{}", err
        if normalized is not None:
            out[name] = normalized
    return out, json.dumps(out, sort_keys=True, separators=(",", ":")), ""


def _read(settings: Optional[Mapping[str, Any]]) -> Any:
    if settings is None:
        from ouroboros.settings_integrity import runtime_setting

        return runtime_setting(SESSION_POLICIES_KEY, None)
    return settings.get(SESSION_POLICIES_KEY)


def engine_session_policies(settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Saved per-engine opt-ins read per engine: a malformed top-level value fails closed to ``{}``, while a
    malformed or unbound individual entry logs a warning and fails closed for that engine without breaking siblings."""
    parsed, error = _parse_object(_read(settings))
    if parsed is None:
        log.warning("Engine session policies unreadable, falling back to short default leash: %s", error)
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for name, entry in parsed.items():
        normalized, err = _validate_entry(name, entry)
        if err:
            log.warning("Engine session policy for %r unreadable, falling back to short default leash: %s", name, err)
            continue
        if normalized is not None:
            out[name] = normalized
    return out


def policy_for_row(row: Optional[Mapping[str, Any]], trust_map: Optional[Mapping[str, Mapping[str, str]]],
                   policies: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Verified startup policy for ``row``: returns ``finish_until`` only when its persisted grant subject matches
    ``row``'s current trusted recipient; otherwise fails closed to the short default."""
    if not isinstance(row, Mapping):
        return dict(DEFAULT_STARTUP_POLICY)
    entry = policies.get(str(row.get("name") or ""))
    expected = subject_for_row(row, trust_map)
    if (isinstance(entry, Mapping) and entry.get("policy") == POLICY_FINISH
            and _valid_duration(entry.get("duration_sec"))
            and expected is not None and normalize_subject(entry.get("subject")) == expected):
        return {"policy": POLICY_FINISH, "duration_sec": int(entry["duration_sec"]), "subject": dict(expected)}
    return dict(DEFAULT_STARTUP_POLICY)


def _subject_from_settings(name: str, settings: Optional[Mapping[str, Any]]) -> Optional[Dict[str, str]]:
    from ouroboros.remote_engines import (ENGINE_CONNECTIONS_KEY, TRUST_KEY, _setting,
                                          normalize_engine_connections, normalize_engine_trust)

    rows, err = normalize_engine_connections(_setting(settings, ENGINE_CONNECTIONS_KEY))
    if err:
        return None
    trust, trust_err = normalize_engine_trust(_setting(settings, TRUST_KEY))
    if trust_err:
        return None
    row = next((item for item in rows if item.get("name") == name), None)
    return subject_for_row(row, trust)


def startup_policy_for(name: str, settings: Optional[Mapping[str, Any]] = None, *,
                       subject: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Effective startup policy dict for ``name`` checked against ``subject`` (or ``settings``'s trusted row)."""
    entry = engine_session_policies(settings).get(str(name or ""))
    if not entry or entry.get("policy") != POLICY_FINISH or not _valid_duration(entry.get("duration_sec")):
        return dict(DEFAULT_STARTUP_POLICY)
    grant = normalize_subject(entry.get("subject"))
    expected = normalize_subject(subject) if subject is not None else _subject_from_settings(str(name or ""), settings)
    if grant is None or expected is None or grant != expected:
        return dict(DEFAULT_STARTUP_POLICY)
    return {"policy": POLICY_FINISH, "duration_sec": int(entry["duration_sec"]), "subject": dict(grant)}


def resolve_start_policy(startup_policy: Optional[Mapping[str, Any]], *, bound_at: Optional[float],
                         now: float, subject: Optional[Mapping[str, Any]] = None) -> Tuple[str, Optional[float]]:
    """``(policy, finish_until)`` from the already-admitted engine row's ``session_policy`` dict.

    Never reads settings from disk. Requires an exact match between the persisted grant ``subject`` and the launch
    recipient ``subject`` (unknown, unbound, or mismatched fails closed to ``stop``). Clamps ``finish_until`` to
    ``bound_at`` (the invocation's original authority time ceiling) when present.
    """
    if not isinstance(startup_policy, Mapping) or startup_policy.get("policy") != POLICY_FINISH:
        return POLICY_STOP, None
    duration = startup_policy.get("duration_sec")
    if not _valid_duration(duration):
        return POLICY_STOP, None
    grant = normalize_subject(startup_policy.get("subject"))
    target = normalize_subject(subject)
    if grant is None or target is None or grant != target:
        return POLICY_STOP, None
    wanted = float(now) + float(duration)
    return POLICY_FINISH, (min(wanted, float(bound_at)) if bound_at is not None else wanted)


def startup_plan(startup_policy: Optional[Mapping[str, Any]], request_max_sec: Any, *,
                 bound_at: Optional[float], now: float,
                 subject: Optional[Mapping[str, Any]] = None) -> Tuple[Optional[float], Dict[str, Any]]:
    """Effective absolute ceiling and optional unconfirmed startup request fields for ``start_deadline``."""
    req_sec = int(request_max_sec or 0)
    req_bound = now + req_sec if req_sec > 0 else None
    effective = (min(float(bound_at), req_bound) if bound_at is not None and req_bound is not None
                 else (float(bound_at) if bound_at is not None else req_bound))
    policy, until = resolve_start_policy(startup_policy, bound_at=effective, now=now, subject=subject)
    fields = {"startup_policy": POLICY_FINISH, "startup_finish_until": until} if policy == POLICY_FINISH else {}
    return effective, fields


def earliest_target(record: Mapping[str, Any], now: float, period_sec: float) -> float:
    """Target epoch for ``remote_deadline.earliest`` (confirmed finish, unconfirmed startup finish, or one period)."""
    if record.get("policy") == POLICY_FINISH and record.get("finish_until"):
        wanted = float(record["finish_until"])
    elif not record.get("confirmed") and record.get("startup_policy") == POLICY_FINISH and record.get("startup_finish_until"):
        wanted = float(record["startup_finish_until"])
    else:
        wanted = now + float(record.get("period_sec") or period_sec)
    bound = record.get("bound_at")
    return min(wanted, float(bound)) if bound is not None else wanted


def settle_startup_confirmation(record: dict, deadline: Mapping[str, Any], local: Optional[float],
                                epoch_fn: Any) -> None:
    """Promote an unconfirmed startup ``finish_until`` request ONLY when the engine's own snapshot proves it.

    Kept separate from later unconfirmed owner presses (``press_id`` / ``change``): a delayed revision-0 snapshot
    still confirms what the engine actually accepted at launch even if an owner press was registered meanwhile,
    as long as no later owner press has already landed (``policy_at``). Requires revision 0, non-inherited origin,
    a measured clock, and a confirmed ``at`` matching ``requested_at`` within 1 second.
    """
    if (record.get("startup_policy") != POLICY_FINISH or record.get("state") == "terminal"
            or record.get("policy_at")):
        return
    req_at = epoch_fn(record.get("requested_at"))
    got_at = epoch_fn(deadline.get("at"))
    if (deadline.get("revision") == 0 and record.get("deadline_origin") != "inherited"
            and local is not None and req_at is not None and got_at is not None
            and abs(got_at - req_at) <= 1.0):
        settled: Any = (POLICY_FINISH, record.get("startup_finish_until"))
        record["policy"], record["finish_until"] = settled
        record["_startup_settled"] = settled
    else:
        record["_startup_settled"] = False
    record.pop("startup_policy", None)
    record.pop("startup_finish_until", None)


def apply_startup_settlement(row: dict, on_disk: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    """Carry startup settlement across ``_write(..., keys=_APPLY_KEYS)`` without letting an unsettled owner press
    discard the initial startup request before the engine's revision-0 snapshot arrives."""
    if row.get("state") == "terminal":
        row.pop("startup_policy", None)
        row.pop("startup_finish_until", None)
        return
    if on_disk.get("startup_policy") and record.get("_startup_settled") is not None:
        row.pop("startup_policy", None)
        row.pop("startup_finish_until", None)
        if (isinstance(record["_startup_settled"], tuple)
                and not on_disk.get("policy_at") and not row.get("policy_at")):
            row["policy"], row["finish_until"] = record["_startup_settled"]


def settle_press_refusal(record: dict, asked: Mapping[str, Any], prior: Optional[Mapping[str, Any]],
                        error: Any, ended_codes: frozenset) -> None:
    """Record a definitive refusal of this still-pending choice, never of a newer or still outstanding press."""
    if error is None or not asked.get("policy"):
        return
    status, code = int(getattr(error, "status_code", 0) or 0), str(getattr(error, "code", "") or "")
    if (not code or not 400 <= status < 500 or status in (401, 407, 408, 429) or code in ended_codes
            or code in ("daemon_unreachable", "run_deadline_revision_conflict",
                        "run_deadline_record_unavailable", "run_deadline_expired")):
        return
    press, change = record.get("press_id"), record.get("change")
    if (press and isinstance(change, Mapping) and change.get("state") == "unconfirmed"
            and asked.get("press_id") == press
            and not (prior is not None and (prior.get("press_id") or prior.get("id")) == press)):
        record["change"] = {**change, "state": "not_applied", "code": code}


def pending_startup_change(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Project an unconfirmed startup ``finish_until`` request as an unconfirmed ``change`` (never confirmed policy)."""
    if (record.get("confirmed") or record.get("state") == "terminal"
            or record.get("startup_policy") != POLICY_FINISH or not record.get("startup_finish_until")):
        return None
    return {"policy": POLICY_FINISH, "finish_until": record.get("startup_finish_until"),
            "at": float(record.get("posted") or record.get("created") or 0),
            "state": "unconfirmed", "code": "unconfirmed"}


def prune_saved_session_policies(body: Mapping[str, Any], stored: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    """Validate ``SESSION_POLICIES_KEY`` and reset opt-ins on engine removal, repoint, subject mismatch, or trust
    loss/change.

    Explicitly saved ``finish_until`` entries must carry the exact current trusted recipient ``subject``. Untouched
    malformed sibling entries already present in ``stored`` are preserved verbatim when saving another engine so one
    malformed sibling row never blocks or gets overwritten by an unrelated edit.
    """
    from ouroboros.remote_engines import (DEFAULT_ENGINE_HOME, ENGINE_CONNECTIONS_KEY, TRUST_KEY,
                                          normalize_engine_connections, normalize_engine_trust)

    if ENGINE_CONNECTIONS_KEY not in body and TRUST_KEY not in body and SESSION_POLICIES_KEY not in body:
        return None, ""
    rows = {row["name"]: row for row in normalize_engine_connections(
        body.get(ENGINE_CONNECTIONS_KEY, stored.get(ENGINE_CONNECTIONS_KEY)))[0]}
    before_rows = {row["name"]: row for row in normalize_engine_connections(stored.get(ENGINE_CONNECTIONS_KEY))[0]}
    before_trust, _ = normalize_engine_trust(stored.get(TRUST_KEY))
    after_trust, _ = normalize_engine_trust(body.get(TRUST_KEY, stored.get(TRUST_KEY)))
    explicit = SESSION_POLICIES_KEY in body
    stored_map, _ = _parse_object(stored.get(SESSION_POLICIES_KEY))
    asked_map, parse_error = _parse_object(body.get(SESSION_POLICIES_KEY)) if explicit else (stored_map, "")
    if asked_map is None:
        return (None, parse_error) if explicit else (None, "")
    kept: Dict[str, Any] = {}
    for name, entry in asked_map.items():
        unchanged_from_stored = isinstance(stored_map, dict) and name in stored_map and stored_map[name] == entry
        row = rows.get(name)
        old = before_rows.get(name)
        if row is None:
            if explicit and not unchanged_from_stored:
                return None, f"{SESSION_POLICIES_KEY}: no engine connection named {name!r} is configured."
            continue
        old_place = (str(old.get("ssh_host") or ""), str(old.get("engine_home") or DEFAULT_ENGINE_HOME)) if old else None
        new_place = (str(row.get("ssh_host") or ""), str(row.get("engine_home") or DEFAULT_ENGINE_HOME))
        old_subject = subject_for_row(old, before_trust)
        new_subject = subject_for_row(row, after_trust)
        identity_changed = (old is not None and old_place != new_place) or (old_subject != new_subject)
        if unchanged_from_stored:
            valid_entry, _ = _validate_entry(name, entry)
            if valid_entry is not None:
                # Never keep or reattach a prior opt-in after trust loss/change, repoint, or subject mismatch.
                if identity_changed or new_subject is None or valid_entry["subject"] != new_subject:
                    continue
                kept[name] = entry
                continue
            if identity_changed:
                continue
            kept[name] = entry
            continue
        normalized, err = _validate_entry(name, entry)
        if err:
            return None, err
        if normalized is None:
            continue
        if new_subject is None:
            return None, (f"{SESSION_POLICIES_KEY}[{name!r}]: trust this engine before allowing sessions there "
                          "to finish on their own.")
        if normalized["subject"] != new_subject:
            return None, (f"{SESSION_POLICIES_KEY}[{name!r}]: subject does not match the saved trusted engine "
                          "identity; reload and try again.")
        kept[name] = normalized
    canonical = json.dumps(kept, sort_keys=True, separators=(",", ":"))
    stored_canonical = (json.dumps(stored_map, sort_keys=True, separators=(",", ":"))
                        if isinstance(stored_map, dict) else None)
    if not explicit and canonical == stored_canonical:
        return None, ""
    return canonical, ""


__all__ = [
    "DEFAULT_STARTUP_POLICY",
    "FINISH_DURATION_MAX_SEC",
    "FINISH_DURATION_MIN_SEC",
    "POLICY_FINISH",
    "POLICY_STOP",
    "SESSION_POLICIES_KEY",
    "SUBJECT_KEYS",
    "apply_startup_settlement",
    "earliest_target",
    "engine_session_policies",
    "normalize_engine_session_policies",
    "normalize_subject",
    "pending_startup_change",
    "policy_for_row",
    "prune_saved_session_policies",
    "resolve_start_policy",
    "settle_press_refusal",
    "settle_startup_confirmation",
    "startup_plan",
    "startup_policy_for",
    "subject_for_ref",
    "subject_for_row",
]
