"""Agent accounts HTTP surface (D30): seven THIN proxies, zero auth logic.

Ouroboros's own Claudexor daemon (``claudexor_daemon.py``) owns every account
fact — profiles, login jobs, device-code custody, the two honest verification
statuses, quota windows. The browser cannot talk to the daemon directly (its
control plane is loopback-Origin-guarded and bearer-token'd; the token must
never reach a page), so these handlers translate: status aggregation, the
owner-initiated daemon wake behind Refresh or explicit Agents activation, the owner's
Restart Claudexor (preview and restart, ``claudexor_restart.py``), login job
create, login job read/cancel/input, login job termination reconcile, and
the credential-profile row actions — removal and the Enabled toggle,
DELETE/PATCH on one route. Nothing here interprets a credential and nothing
here stores one.

Login-job wire contract (frozen, ``ClaudexorLoginJobResponse`` /
``ClaudexorLoginJobProblem`` in ``gateway/contracts.py``): every operation
answers ONE envelope with ONE top-level bare ``job`` — create adds its
create-only metadata beside it, input keeps its ``ok`` bit, and the snapshot
poll passes the daemon's own ``{job, cursor, sequence, deviceCode?}`` envelope
through VERBATIM (it already has that shape; wrapping it again was issue #124's
double ``job.job``). Daemon 404/410 job-absence verdicts pass through for
poll/cancel/reconcile; typed 409 passes through only for input and reconcile,
with stable ``code`` plus ``required_actions`` when the engine names the
continuation. A create-time daemon 400/409 — or the frozen retryable 503
terminal-transport probe verdict — passes through with its status, code,
actions and the engine's own sentence; an untyped create 409 adds
``context.active_login`` when the same daemon reads back exactly one current
login job of that harness (#5499). Connect maintenance problems also keep
the engine's status, context and retryability. Outside that maintenance branch,
transport/discovery failures, other daemon 5xx and untyped poll/cancel conflicts
collapse to this proxy's honest 503.

Login shapes ("красота-сначала", D30): a structural link/device-code card
wherever the engine can host the flow itself — codex by its page or a device
code, and other harnesses according to the engine's per-harness, host-effective
``setupLogin`` fact: the job snapshot's transient overlay carries the sign-in
link and supported input. Only a legacy row that truly omits that field may
consult the old engine-global operations catalog. Explicit null delegates
support to the typed setup-create admission; malformed current evidence never
falls back. ``external_terminal`` produces a labelled, platform-correct
copy-paste command for the USER'S OWN terminal. Before any
profile/job mutation, the serving handshake's version/build/entry selects the
preserved packaged Node + runtime entry and that entry's fresh probe must
advertise ``setup_attach``; old probes without the additive role are honestly
unsupported. The exact argv is retained through job creation and rendered only
after its id exists, demoted card-side to a collapsed Advanced affordance.
There is no PATH-CLI or in-app terminal surface, and none may be added.
"""

from __future__ import annotations

import asyncio
import copy
import datetime
import logging
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.gateway._helpers import json_error, request_json_or
from ouroboros.gateway.claudexor_passive import roster_error

log = logging.getLogger(__name__)

# The three read states of one status facet (see the `reads` block below).
READ_OK = "ok"
READ_NOT_READ = "not_read"
READ_FAILED = "failed"

# An EXPLICIT "daemon" transport is DELIBERATELY not accepted from the
# browser: on a pre-disclosure engine it is the macOS Terminal.app handoff,
# and D30 forbids that mechanism outright. Whether an OMITTED transport may
# default to the engine-hosted flow is decided per-engine from the
# /v2/operations catalog (see _login_disclosure_native), never assumed.
_LOGIN_TRANSPORTS = ("", "client_pty")
_TERMINAL_TRANSPORT_ERROR_CODES = {
    "terminal_transport_unavailable",
    "terminal_transport_unsupported",
    "terminal_transport_probe_failed",
    "terminal_transport_failed",
}

# The engine advertises its disclosure-driven login modes (3.3.7 contract) by
# implementing the setup-job input route: `POST /v2/setup/jobs/:id/input`
# ships in the same engine change that makes claude/cursor login jobs
# disclosure-driven (oauth_url in the snapshot overlay, no Terminal). One
# structural marker for the one feature, and it is the catalog ID — the
# engine's own stable identifier for the operation, not the path spelling.
_LOGIN_INPUT_OPERATION_ID = "post:setup.jobs.id.input"

# Current engines publish the EFFECTIVE setup-login choice on each harness
# row. Keep the four wire states separate: omission is the one legacy signal;
# explicit null requires the authoritative setup-create admission; a valid
# object selects a transport; and a malformed/current row is a capability gap,
# never permission to guess from the old engine-global operation catalog.
_SETUP_LOGIN_ABSENT = "absent"
_SETUP_LOGIN_NULL = "null"
_SETUP_LOGIN_OBJECT = "object"
_SETUP_LOGIN_MALFORMED = "malformed"
_SETUP_LOGIN_TRANSPORTS = {
    "in_app": "",
    "external_terminal": "client_pty",
}

# An HTTP 409 the engine did not type: Claudexor 3.6.0's duplicate profile,
# and setup-create's refusal beside another active login job of the harness.
# Neither spelling says which; only an exact read from the same daemon explains
# one (the profile row below, ``_active_login`` for setup-create), never prose.
_UNTYPED_CONFLICT_CODES = {"http_409", "internal_error"}


def _harness_setup_login(capabilities: Dict[str, Any], harness: str) -> Tuple[str, str]:
    """Return ``(wire_state, mode)`` for exactly one harness catalog row.

    The wire deliberately makes ``setupLogin`` optional *and* nullable. An old
    3.6.0-shaped row omits it; a current producer owns the key and emits either
    null or ``{mode}``. Missing/duplicate harness rows and invalid values are
    malformed current evidence, not legacy omission.
    """
    rows = capabilities.get("harnesses") if isinstance(capabilities, dict) else None
    if not isinstance(rows, list):
        return _SETUP_LOGIN_MALFORMED, ""
    matches = [row for row in rows
               if isinstance(row, dict) and str(row.get("id") or "") == harness]
    if len(matches) != 1:
        return _SETUP_LOGIN_MALFORMED, ""
    row = matches[0]
    if "setupLogin" not in row:
        return _SETUP_LOGIN_ABSENT, ""
    setup = row.get("setupLogin")
    if setup is None:
        return _SETUP_LOGIN_NULL, ""
    if not isinstance(setup, dict):
        return _SETUP_LOGIN_MALFORMED, ""
    mode = setup.get("mode")
    if not isinstance(mode, str) or mode not in _SETUP_LOGIN_TRANSPORTS:
        return _SETUP_LOGIN_MALFORMED, ""
    return _SETUP_LOGIN_OBJECT, mode


def _credential_profile_registered(payload: Dict[str, Any], harness: str,
                                   profile_id: str) -> bool:
    """Whether an exact named profile exists in the daemon's canonical read."""
    profiles = payload.get("profiles") if isinstance(payload, dict) else None
    if not isinstance(profiles, list):
        return False
    for wrapper in profiles:
        profile = wrapper.get("profile") if isinstance(wrapper, dict) else None
        if not isinstance(profile, dict):
            continue
        if (str(profile.get("harness_id") or "") == harness
                and str(profile.get("profile_id") or "") == profile_id):
            return True
    return False


def _login_disclosure_native(operations: List[Dict[str, Any]]) -> bool:
    """Legacy compatibility: did the old engine publish setup-job input?

    True iff the ``/v2/operations`` catalog advertises the setup-job input
    route under its EXACT catalog id. The path spelling is deliberately NOT a
    second, independent way to answer yes: a route template is a much weaker
    identifier (any engine that ever mounted that shape, under any id, would
    pass), and a false positive here is the expensive direction — it sends an
    OLD engine down the transportless path, whose daemon-side default is the
    macOS Terminal.app handoff D30 forbids. A false NEGATIVE only costs the
    attach fallback, which works on every engine. Pure for unit tests; a
    caller that could not READ the catalog must pass [] and get False. Current
    per-harness rows never use this engine-global signal."""
    for op in operations:
        if not isinstance(op, dict):
            continue
        if str(op.get("id") or "") == _LOGIN_INPUT_OPERATION_ID:
            return True
    return False


def _catalog_login_capable_harness_ids(catalog: Dict[str, Any]) -> "set | None":
    """Harnesses whose current catalog row offers a sign-in on this host.

    The engine fills ``setupLogin`` on every row in the same sweep as the row:
    an object when the adapter declares a managed subscription login and its
    vendor login command resolves here, null otherwise. That is the "an
    account you LOG INTO" discriminator, already in the catalog the status read
    holds, so this read need not wait for ``/v2/harnesses`` (a doctor sweep of
    every harness, seconds on a busy host). The raw-api/openrouter adapters
    authenticate with an API key only and are null: projecting them into the
    accounts panel gave them "Log in" buttons no flow can honor.

    The catalog is evidence only when every row is in a current wire state, as
    ``_harness_setup_login`` reads it for sign-in: null or a known mode. An
    empty row list, a legacy row that omits the key, a malformed value, an
    unknown mode or a duplicate id answers ``None``, and the caller derives the
    set from the manifests as before (an engine with a new mode takes that
    slower path until ``_SETUP_LOGIN_TRANSPORTS`` learns it, as sign-in must).
    A set, even empty, is authoritative. Pure for unit tests."""
    rows = catalog.get("harnesses") if isinstance(catalog, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    capable: set = set()
    for row in rows:
        harness = str(row.get("id") or "") if isinstance(row, dict) else ""
        state = _harness_setup_login(catalog, harness)[0] if harness else _SETUP_LOGIN_MALFORMED
        if state == _SETUP_LOGIN_OBJECT:
            capable.add(harness)
        elif state != _SETUP_LOGIN_NULL:
            return None
    return capable


def _login_capable_harness_ids(rows: List[Dict[str, Any]]) -> "set | None":
    """Harnesses whose manifest declares a ``native_session`` auth source.

    The manifest answer for a catalog that is not current evidence
    (``_catalog_login_capable_harness_ids`` answered ``None``: a legacy engine,
    an unread catalog, a malformed row): ``native_session`` in a readable
    manifest, read from ``/v2/harnesses``. A row whose vendor program is not
    installed carries no manifest.

    Returns ``None`` when the response carried ZERO readable manifests overall
    — the answer succeeded but says nothing about auth, so callers must fail
    open exactly like an unreachable read (a blip must not blank the panel).
    Pure for unit tests."""
    capable = set()
    readable = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        manifest = row.get("manifest")
        if not isinstance(manifest, dict):
            continue
        readable += 1
        profile = manifest.get("capability_profile")
        auth = profile.get("auth") if isinstance(profile, dict) else None
        sources = auth.get("supported_sources") if isinstance(auth, dict) else None
        if any(str(s) == "native_session" for s in sources or []):
            capable.add(str(row.get("id") or ""))
    return capable if readable else None


def _saved_subscription_profile(wrapper: Any) -> bool:
    """Whether ONE roster row is a saved subscription account.

    The engine records the account's credential kind; a subscription kind (the
    core's include-list, ``gateway.onboarding._SUBSCRIPTION_CREDENTIAL_KINDS``)
    names a sign-in family whatever its program's presence. An api_key-kind
    profile is not one. This is a fact about the ROW, never about the harness:
    a neighbour's subscription says nothing about this row's credential.
    Pure for unit tests."""
    from ouroboros.gateway.onboarding import _SUBSCRIPTION_CREDENTIAL_KINDS

    if not isinstance(wrapper, dict):
        return False
    profile = wrapper.get("profile")
    if not isinstance(profile, dict):
        return False
    return profile.get("credential_kind") in _SUBSCRIPTION_CREDENTIAL_KINDS


def _account_row_visible(harness_id: str, capable) -> bool:
    """Account-surface predicate for a CATALOG row: login capability (the
    catalog's ``setupLogin``, or the manifests on an engine whose catalog is not
    current evidence). Deliberately NOT "keep all unknown rows": that would
    resurrect raw-api, which is the exact leak this filter closes.
    ``capable is None`` (no readable evidence at all) fails open."""
    return capable is None or harness_id in capable


def _account_profile_visible(wrapper: Any, capable) -> bool:
    """Whether ONE credential-profile row belongs on the account surface.

    Two separate facts, never merged into one list: the HARNESS offers a
    sign-in on this host (the catalog's ``setupLogin``, or the manifests when
    the catalog is not current evidence), OR this very ROW is a saved
    subscription account. The second is per row: a harness whose program is
    missing keeps ITS subscription account in view, while an api_key profile of
    the same harness gains nothing from that neighbour. ``capable is None``
    (no readable evidence at all) fails open, as before."""
    if capable is None:
        return True
    profile = wrapper.get("profile") if isinstance(wrapper, dict) else None
    harness = str(profile.get("harness_id") or "") if isinstance(profile, dict) else ""
    return harness in capable or _saved_subscription_profile(wrapper)


# One status read per variant (with or without per-harness models) at a time: concurrent
# requests join the read in flight instead of fanning the daemon out again. Each facet
# keeps its own last answered read per daemon home (the catalog per variant: its rows carry
# models or not), so a failed or unasked facet serves that value again, stale, under its
# own observation time and this read's error.
_STATUS_LOCK = threading.Lock()
_ACCOUNT_WRITE_LOCK = threading.Lock()  # RPC + confirmation order, never held by a reader
_STATUS_IN_FLIGHT: Dict[tuple, Future] = {}
_ACCOUNTS_REVISION = 0  # raised under _STATUS_LOCK by an account change or a sign-in seen settled; read lock-free
_STATUS_READ_SEQUENCE = 0
_FACET_MEMORY: Dict[Tuple[str, str, bool], Dict[str, Any]] = {}
_FACET_FIELDS = {"catalog": ("harnesses",), "accounts": ("profiles",),
                 "quota": ("quota", "quota_absences", "availability_scope")}


def _status_payload(include_models: bool, *, join: bool = True, prefer_newer: bool = False) -> Dict[str, Any]:
    """Join the same variant in flight unless the caller needs a post-event read.
    Every caller gets its own copy."""
    from ouroboros.claudexor_daemon import owned_config_dir

    global _STATUS_READ_SEQUENCE
    with _STATUS_LOCK:
        revision = _ACCOUNTS_REVISION
        key = (str(owned_config_dir()), include_models, revision)
        shared = _STATUS_IN_FLIGHT.get(key) if join else None
        owner = shared is None
        if owner:
            _STATUS_READ_SEQUENCE += 1
            sequence = _STATUS_READ_SEQUENCE
            shared = Future()
            if join:
                _STATUS_IN_FLIGHT[key] = shared
    if owner:
        try:
            newer: set[str] = set()
            answer = _with_facet_memory(
                _read_status_payload(include_models), include_models,
                account_revision=revision, read_sequence=sequence, newer=newer)
            shared.set_result((answer, newer))
        except BaseException as exc:
            shared.set_exception(exc)
        finally:
            with _STATUS_LOCK:
                if _STATUS_IN_FLIGHT.get(key) is shared:
                    del _STATUS_IN_FLIGHT[key]
    # A completed Future can still be waiting in another request's consumer.
    # Check after that wait too: PATCH/DELETE may have confirmed in the meantime.
    answer, newer = shared.result()
    payload = coherent_accounts(copy.deepcopy(answer), revision)
    # Accounts reports what this call read. Setup can also use an overlapping
    # successful read of the same revision, never an unanswered facet's cache.
    if prefer_newer and revision == _ACCOUNTS_REVISION:
        for facet in newer:
            payload["reads"][facet] = READ_OK
            payload["facets"][facet]["stale"] = False
            if facet == "accounts":
                payload["unified_accounts"] = True
    return payload


def account_read_revision() -> int:
    return _ACCOUNTS_REVISION


def coherent_accounts(payload: dict, revision: int) -> dict:
    """A read crossing a confirmed write cannot publish pre-write membership; its discarded
    answer carries no failure of its own (a failed attempt stays in the reader's log).

    The event loop runs this fence while a worker may hold ``_STATUS_LOCK`` copying a large
    catalog. The revision only grows, under that lock: an unchanged one is answered without
    it, and only a crossed read takes it, to read the held memory whole."""
    if revision == _ACCOUNTS_REVISION:
        return payload
    with _STATUS_LOCK:
        payload = {**payload, "reads": {**payload["reads"], "accounts": READ_NOT_READ},
                   "profiles": {}, "unified_accounts": False}
        if "accounts" in (payload.get("read_errors") or {}):
            payload["read_errors"] = {key: value for key, value in payload["read_errors"].items()
                                      if key != "accounts"}
        if "facets" in payload:
            held = _FACET_MEMORY.get((str(payload.get("config_dir") or ""), "accounts", False))
            payload.update(copy.deepcopy(held["value"]) if held else {})
            payload["facets"] = {**payload["facets"], "accounts": {
                "observed_at": held["observed_at"] if held else None,
                "stale": bool(held), "error": None}}
            policy = _FACET_MEMORY.get((str(payload.get("config_dir") or ""), "login_policy", False))
            if policy:
                payload["profiles"] = {**payload["profiles"], "login_capable_harnesses": copy.deepcopy(policy["value"])}
    return payload


def _account_changed(harness: str, profile_id: str, enabled=None, *, home: str | None = None) -> None:
    global _ACCOUNTS_REVISION
    from ouroboros.claudexor_daemon import owned_config_dir

    home = str(owned_config_dir()) if home is None else home
    with _STATUS_LOCK:
        _ACCOUNTS_REVISION += 1
        for ((source_home, facet, _), held) in _FACET_MEMORY.items():
            if source_home != home or facet != "accounts":
                continue
            roster = held["value"]["profiles"]
            wrappers = roster.get("profiles", [])
            roster["profiles"] = [
                ({**row, "profile": {**row["profile"], "enabled": enabled}} if enabled is not None else None)
                if (row.get("profile", {}).get("harness_id") == harness
                    and row.get("profile", {}).get("profile_id") == profile_id) else row
                for row in wrappers]
            roster["profiles"] = [row for row in roster["profiles"] if row is not None]
            roster["accountPools"] = []
            roster.pop("routing_evidence", None)
            roster.pop("routing_evidence_read", None)
    from ouroboros.subscription_census import account_changed

    account_changed(enabled)  # a removal or disable marks the census pending; every change asks for a read


_LOGIN_SETTLED = frozenset({"succeeded", "failed", "cancelled", "timed_out", "interrupted_unknown", "not_supported"})


def _advance_accounts_revision() -> None:
    global _ACCOUNTS_REVISION
    with _STATUS_LOCK:
        _ACCOUNTS_REVISION += 1


def _login_seen(envelope: Dict[str, Any]) -> Dict[str, Any]:
    """A sign-in job seen settled may have changed what the engine says of its account (Claudexor #793: Google can
    refuse a signed-in account where it runs). Reads begun before this answer cannot speak for that roster: the
    revision moves, so a full or passive read asked after it, from any window, never joins an older one, and one that
    crosses it is discarded (``coherent_accounts``). The held roster is not edited: no account was written."""
    job = envelope.get("job") if isinstance(envelope, dict) else None
    if isinstance(job, dict) and job.get("state") in _LOGIN_SETTLED:
        _advance_accounts_revision()
    return envelope


def _with_facet_memory(payload: Dict[str, Any], include_models: bool = False,
                       *, account_revision: int | None = None,
                       newer: set[str] | None = None,
                       read_sequence: int | None = None) -> Dict[str, Any]:
    """Stamp ``facets`` and serve each unanswered facet's last answered value as stale.

    An ``ok`` read replaces the facet's memory and observation time: the time the engine
    dated the facet with (the catalog's ``generatedAt``: the engine may answer from a recent
    composition), else the completion of that facet's own read, else this read's time. A
    ``failed`` or ``not_read`` facet keeps both (a stale value never refreshes its timestamp)
    and carries this read's typed error. ``reads`` still states what THIS read established."""
    from ouroboros.utils import utc_now_iso

    global _STATUS_READ_SEQUENCE
    now, home = utc_now_iso(), str(payload.get("config_dir") or "")
    completed = payload.pop("_facet_observed_at", {})  # when each facet's own read completed
    errors = payload.pop("_facet_errors", {})
    engine_dated = payload.pop("_facet_observed", {})  # the time the engine dated a facet with
    facets: Dict[str, Dict[str, Any]] = {}
    with _STATUS_LOCK:
        if read_sequence is None:
            _STATUS_READ_SEQUENCE += 1
            read_sequence = _STATUS_READ_SEQUENCE
        # Login eligibility and roster membership are independent reads. A
        # refused roster may retain old rows, never overwrite newer eligibility.
        policy_key = (home, "login_policy", False)
        policy = _FACET_MEMORY.get(policy_key)
        roster = payload.get("profiles") or {}
        if "login_capable_harnesses" in roster and (not policy or policy["sequence"] <= read_sequence):
            _FACET_MEMORY[policy_key] = policy = {
                "sequence": read_sequence, "value": copy.deepcopy(roster["login_capable_harnesses"])}
        if account_revision is not None and account_revision != _ACCOUNTS_REVISION:
            payload["reads"]["accounts"] = READ_NOT_READ
            payload["profiles"] = {}
            payload["unified_accounts"] = False
            errors.pop("accounts", None)  # discarded, not failed
        # Optional resources keep their own order (as in the browser's merge). An answered quota
        # read whose operations catalog was unread could not negotiate them: it observed none, so
        # it neither erases the last observed list nor outranks an earlier read's own.
        answered = payload["reads"]["quota"] == READ_OK
        resources_key = (home, "resources", False)
        resources = _FACET_MEMORY.get(resources_key)
        if (answered and ("resources" in payload or payload.get("resource_capabilities_read") != READ_FAILED)
                and (not resources or resources["sequence"] <= read_sequence)):
            _FACET_MEMORY[resources_key] = resources = {
                "sequence": read_sequence, "value": copy.deepcopy(payload.get("resources"))}
        for facet, fields in _FACET_FIELDS.items():
            key = (home, facet, include_models and facet == "catalog")
            held = _FACET_MEMORY.get(key)
            if (payload["reads"][facet] == READ_OK and held
                    and held["sequence"] > read_sequence):
                if (newer is not None and facet in ("accounts", "catalog") and not errors.get(facet)
                        and held.get("revision") == account_revision == _ACCOUNTS_REVISION):
                    newer.add(facet)
                payload["reads"][facet] = READ_NOT_READ
                if facet == "accounts":
                    payload["unified_accounts"] = False
            if payload["reads"][facet] == READ_OK:
                _FACET_MEMORY[key] = held = {
                    "sequence": read_sequence, "revision": account_revision,
                    "observed_at": _engine_time(engine_dated.get(facet)) or completed.get(facet, now),
                    "value": copy.deepcopy({name: payload[name] for name in fields if name in payload})}
            else:
                # The scope binds the held rows. A resource list stays beside them from a read at
                # least as new as this one (its own included), or stale when this read answered none.
                if facet == "quota":
                    payload.pop("resources", None)
                    payload.pop("availability_scope", None)
                payload.update(copy.deepcopy(held["value"]) if held else {})
                if (facet == "quota" and resources and resources["value"] is not None
                        and (not answered or resources["sequence"] >= read_sequence)):
                    payload["resources"] = copy.deepcopy(resources["value"])
            facets[facet] = {"observed_at": held["observed_at"] if held else None,
                             "stale": bool(held) and payload["reads"][facet] != READ_OK,
                             "error": errors.get(facet)}
        if policy:
            payload["profiles"] = {**payload.get("profiles", {}), "login_capable_harnesses": copy.deepcopy(policy["value"])}
    payload["facets"] = facets
    return payload


def _engine_time(value: Any) -> Optional[str]:
    """An engine's ISO timestamp as UTC ``isoformat``; None when absent, unreadable or naive."""
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return moment.astimezone(datetime.timezone.utc).isoformat() if moment.tzinfo else None
    except (ValueError, OverflowError):  # unparseable, or past what UTC can hold
        return None


def _read_status_payload(include_models: bool) -> Dict[str, Any]:
    """One uncached status fan-out; a facet's refusal rides ``_facet_errors``, never the daemon state."""
    from ouroboros.claudexor_daemon import get_owned_daemon, owned_config_dir, timed_out
    from ouroboros.gateways.claudexor import (
        ClaudexorGateway,
        ClaudexorUnavailable,
        discover_daemon_at,
    )
    from ouroboros.subagents import subagent_last_delegation
    from ouroboros.utils import utc_now_iso

    daemon = get_owned_daemon().status_dict()
    payload: Dict[str, Any] = {
        "daemon": daemon,
        "config_dir": str(owned_config_dir()),
        "harnesses": [],
        "profiles": {},
        "quota": [],
        "quota_absences": [],
        # /v2/operations is distinct from agent_capabilities (reads.catalog).
        "resource_capabilities_read": READ_NOT_READ,
        # PROVENANCE, per independent facet (BIBLE P1: missing data is a GAP,
        # never a value). `[]`/`{}` alone cannot say WHETHER the daemon was
        # asked: the owner's panel printed "no account connected" for three
        # harnesses while two claude profiles, a cursor profile and two native
        # sessions sat on disk, simply because a lazily-started daemon had not
        # been asked. `ok` — this facet was read and its collection is
        # AUTHORITATIVE (empty means empty); `not_read` — never asked, either
        # because no daemon was running or because discovery/handshake died
        # BEFORE the fan-out and left every facet untouched; `failed` — asked, and
        # no usable answer came back: the read refused, or the body arrived in a
        # shape the facet does not promise. Facets are
        # independent because one fan-out read can fail while its siblings land.
        "reads": {
            "catalog": READ_NOT_READ,
            "accounts": READ_NOT_READ,
            "quota": READ_NOT_READ,
        },
        # True when THIS read's roster is the unified account model, the only
        # one the accounts facet answers (``claudexor_passive.roster_error``).
        # A pre-unified roster fails that facet as `account_model_unsupported`;
        # the operations catalog never decides it.
        "unified_accounts": False,
        # The Subagents section's «last delegated run» receipt — Ouroboros's
        # own projection, not daemon truth, so it is served even with the
        # daemon down. {} = no delegated run recorded (absence, not a default).
        "subagent_last_delegation": subagent_last_delegation(),
    }
    if daemon.get("state") != "running":
        return payload
    try:
        endpoint = discover_daemon_at(owned_config_dir())
        with ClaudexorGateway(endpoint) as gateway:
            gateway.handshake()
            payload["daemon"]["engine_version"] = gateway.engine_version

            def _quota_state() -> Dict[str, Any]:
                from ouroboros.claudexor_observations import read_quota
                from ouroboros.gateways.claudexor import account_resource_capabilities

                try:
                    capabilities = account_resource_capabilities(operations_call.result())
                    payload["resource_capabilities_read"] = READ_OK
                except Exception:
                    payload["resource_capabilities_read"] = READ_FAILED
                    capabilities = account_resource_capabilities([])
                payload["resource_capabilities"] = capabilities
                reader = getattr(gateway, "quota_state", None)
                if callable(reader):
                    return read_quota(gateway, require_resources=capabilities["read"])
                # Compatibility for old embedded gateway doubles. The shipped
                # gateway has quota_state; its shared reader preserves one
                # complete evidence epoch, including negotiated legacy resources.
                return {"snapshots": gateway.quota_snapshots(), "absences": []}

            def _capability_marks() -> Dict[str, Any] | None:
                from ouroboros.gateways.claudexor_routing import (
                    capability_marks_supported, observation_marks_supported, read_capability_marks,
                )
                from ouroboros.utils import utc_now_iso

                # Optional and passive: an engine that does not advertise the rows (or
                # whose catalog is unreadable: resource_capabilities_read owns that) is
                # not asked, and a failed read is one dated fact, never "no marks".
                try:
                    ops = operations_call.result()
                    if not capability_marks_supported(ops):
                        return None
                    include_obs = observation_marks_supported(ops)
                except Exception:
                    return None
                try:
                    return {"evidence": read_capability_marks(gateway, include_observations=include_obs)}
                except Exception:
                    return {"failed_at": utc_now_iso()}
            # The catalog, profile and quota reads are INDEPENDENT GETs over one
            # thread-safe httpx client, and each can cost SECONDS daemon-side.
            # Serialized, the panel waited for their SUM — ~23s on a warm daemon
            # with nothing on screen; fanned out it waits for the slowest. The
            # manifest read (`/v2/harnesses`, a doctor sweep of every harness) is
            # not in the fan-out: the catalog's `setupLogin` answers login
            # eligibility, and the manifests are asked below only when the catalog
            # is not current evidence. Failure semantics are per-facet: each
            # result is classified on its own (see `_facet_outcome`), a refusal
            # surfaces as that facet's own typed error below WITHOUT downgrading
            # the siblings that landed, and a manifest refusal still fails OPEN.
            with ThreadPoolExecutor(max_workers=5) as pool:
                operations_call = pool.submit(lambda: gateway.operations())
                catalog_call = pool.submit(gateway.agent_capabilities)
                profiles_call = pool.submit(gateway.credential_profiles)
                quota_call = pool.submit(_quota_state)
                marks_call = pool.submit(_capability_marks)
                # Accounts/quota may have answered long before a slow catalog.
                # Their read-time stamps must not acquire the catalog's delay.
                observed = payload["_facet_observed_at"] = {}
                for facet, call in (("catalog", catalog_call), ("accounts", profiles_call), ("quota", quota_call)):
                    call.add_done_callback(lambda _done, facet=facet: observed.__setitem__(facet, utc_now_iso()))
                # Deferred lookup on purpose: the failure of THIS read (or a
                # transport double that lacks the method) must land inside the
                # future, where the absorbed fail-closed handling below owns it.
            # Classify every submitted future INDEPENDENTLY, before consuming
            # any of them. Reading `.result()` in sequence would make a facet's
            # verdict depend on which sibling raised first — a catalog failure
            # would leave `accounts` reported as unread even though its own read
            # succeeded. Each facet answers only for itself.
            catalog_outcome = _facet_outcome(catalog_call, envelope=("harnesses",))
            profiles_outcome = _facet_outcome(profiles_call, check=roster_error)
            quota_outcome = _facet_outcome(
                quota_call,
                envelope=("snapshots",),
                list_fields=("snapshots",),
            )
            payload["reads"] = {
                "catalog": catalog_outcome[0],
                "accounts": profiles_outcome[0],
                "quota": quota_outcome[0],
            }
            # A refused facet keeps its own typed error; the daemon that answered the
            # handshake and its other facets stay as read (no whole-payload `unreachable`).
            payload["_facet_errors"] = {
                facet: getattr(outcome[2], "code", outcome[2]) or "malformed_response"
                for facet, outcome in (("catalog", catalog_outcome), ("accounts", profiles_outcome),
                                       ("quota", quota_outcome)) if outcome[0] == READ_FAILED}
            payload["unified_accounts"] = profiles_outcome[0] == READ_OK
            catalog = catalog_outcome[1] if catalog_outcome[0] == READ_OK else {}
            payload["_facet_observed"] = {"catalog": catalog.get("generatedAt")}
            # Account surfaces show only harnesses with a login concept: the
            # catalog's own `setupLogin` when the catalog is current evidence,
            # otherwise (a legacy engine, an unread catalog, a malformed row) the
            # manifests, read once now. On a transient manifest-read failure — or
            # a successful read with zero readable manifests (the helper answers
            # None) — fail OPEN (no filter): a blip must not blank the panel. The
            # manifest read is deliberately NOT a facet: it is a filter input, and
            # its failure is already absorbed rather than reported.
            capable = _catalog_login_capable_harness_ids(catalog)
            if capable is None:
                try:
                    capable = _login_capable_harness_ids(gateway.harnesses())
                except ClaudexorUnavailable:
                    capable = None
            # The operations catalog gates other capabilities (per-account model
            # catalogs below, resources, marks); an unreadable one withholds only
            # them, absorbed like the manifest read, never a reported facet.
            operations = []
            try:
                operations = operations_call.result()
            except Exception:
                log.debug("operations catalog read failed; capability-gated reads are skipped",
                          exc_info=True)
            rows: List[Dict[str, Any]] = []
            for row in catalog.get("harnesses") or []:
                if not isinstance(row, dict):
                    continue
                if not _account_row_visible(str(row.get("id") or ""), capable):
                    continue
                projected = {
                    "id": str(row.get("id") or ""),
                    "display_name": str(row.get("displayName") or row.get("id") or ""),
                    "status": str(row.get("status") or ""),
                    "enabled": bool(row.get("enabled")),
                    "provider_family": str(row.get("providerFamily") or ""),
                    "access_profiles_supported": [
                        str(v) for v in row.get("accessProfilesSupported") or []
                    ],
                }
                rows.append(projected)
            if include_models:
                _attach_model_catalogs(gateway, rows, operations)
            payload["harnesses"] = rows
            profiles = profiles_outcome[1] if profiles_outcome[0] == READ_OK else {}
            # Full Accounts owns this login-eligibility presentation policy. The
            # passive roster remains raw; its browser merge carries this evidence
            # forward instead of deriving login support from catalog membership.
            # The published list is the login CAPABILITY itself (the catalog's
            # `setupLogin`, or the manifests when the catalog is not current
            # evidence). A saved subscription account is a ROW-level fact and
            # never enlarges this list: an api_key profile of the same harness
            # must not inherit a sign-in it never had. Capability and roster are
            # independent reads, so a refused roster still publishes the
            # capability the catalog already answered.
            if profiles_outcome[0] == READ_OK or capable is not None:
                profiles = {**profiles, "login_capable_harnesses": sorted(capable) if capable is not None else None}
            wrappers = profiles.get("profiles") if isinstance(profiles, dict) else None
            if capable is not None and isinstance(wrappers, list):
                # Named credential-profile wrappers leak like catalog rows: an
                # api_key-kind profile registered for a non-loginable harness
                # would render a fake-loginable account row. A SAVED
                # SUBSCRIPTION account of that harness keeps its own row (its
                # program may be missing, so its catalog row offers no
                # sign-in): the exception is per row, never per family. An old
                # client's `harnessAccounts` carrier rides through unread.
                profiles["profiles"] = [
                    w for w in wrappers if _account_profile_visible(w, capable)
                ]
            marks = marks_call.result()
            if profiles_outcome[0] == READ_OK and marks is not None:
                # The open roster envelope carries them (public schema unchanged):
                # marks only beside a successful account read, a failure once.
                profiles = ({**profiles, "routing_evidence": marks["evidence"]} if "evidence" in marks else
                            {**profiles, "routing_evidence_read": {"state": READ_FAILED, "observed_at": marks["failed_at"]}})
            payload["profiles"] = profiles
            quota = quota_outcome[1] if quota_outcome[0] == READ_OK else {}
            raw_snapshots = quota.get("snapshots") if isinstance(quota, dict) else None
            raw_absences = quota.get("absences") if isinstance(quota, dict) else None
            payload["quota"] = [
                row for row in (raw_snapshots if isinstance(raw_snapshots, list) else [])
                if isinstance(row, dict)
            ]
            payload["quota_absences"] = [
                row for row in (raw_absences if isinstance(raw_absences, list) else [])
                if isinstance(row, dict)
            ]
            if isinstance(quota.get("resources"), list):
                payload["resources"] = quota["resources"]
            if "availability_scope" in quota:
                payload["availability_scope"] = quota["availability_scope"]
    except ClaudexorUnavailable as exc:
        payload["daemon"].update(state="unreachable", silent=timed_out(exc), last_error=f"{exc.code}: {exc}")
        # A failure BEFORE the fan-out (discovery, handshake) leaves every facet
        # at its `not_read` default, each carrying the error that kept it unasked.
        payload["_facet_errors"] = {facet: exc.code for facet in payload["reads"]}
    return payload


def _harness_models(gateway, harness_id, per_account, profile_id="", families="unread", contexts="", route=""):
    """The native program inventory for one agent session, on Auto or its exact credential. ``families`` is the
    serving catalog's ``model_families_declaration``, returned as the row's ``model_families``: only ``declared``
    asks each account catalog for the ``family/<key>`` selectors the engine resolves for it (``[]`` = none, an
    account without the field = not read); ``undeclared`` is an engine without families; ``unread`` says nothing.
    ``contexts`` is ``model_contexts_declaration``, given only by an explicit read of the context offers: its
    ``declared`` asks for ``modelContexts`` the same way. ``route`` narrows the accounts view to one credential route
    (``local_session`` hides the api-key accounts' rows): the caller negotiates that declaration first."""
    from ouroboros.gateway.models import account_catalog_models
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if not per_account:
        if profile_id:
            raise ClaudexorUnavailable("profile_catalog_unsupported", "This engine cannot list models for a pinned agent account.")
        return {"models": gateway.harness_models(harness_id), "model_families": families}
    catalog = gateway.harness_model_catalog(harness_id, view="accounts",
                                           **({"credential_profile_id": profile_id} if profile_id else {}),
                                           **({"route": route} if route else {}),
                                           **({"include_model_families": True} if families == "declared" else {}),
                                           **({"include_model_contexts": True} if contexts == "declared" else {}))
    models = [
        {**model, "credential_profile_id": account.get("credentialProfileId"),
         "availability": account.get("availability"), "problem": account.get("problem"),
         "provenance": source.get("provenance"), "observed_at": source.get("observedAt"),
         "catalog_source": source.get("source")}
        for account, source, model in account_catalog_models(catalog)
    ]
    return {"models": models, "model_catalog": catalog, "model_families": families}


def session_model_catalog(harness_id, profile_id, contexts=False):
    """Read one native session inventory on demand, without asking other programs or waking the engine. ``contexts``
    reads the account-scoped offers on the engine that serves local native runs; ordinary discovery stays on the
    owned engine. A work-scope answer must not be joined with the owned account roster, even for equal profile IDs.
    The unpinned offers read is route-scoped to ``local_session`` where the serving operation declares the filter:
    a mixed roster's api-key account never answers that read (the engine reads its rows generation-free), so its row
    alone would leave every subscription's windows unconfirmed in Auto. A pinned read stays unscoped: its pin names
    the one account asked."""
    from ouroboros import execution_domain
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.gateways.claudexor_metadata import (
        HARNESS_MODELS_PATH, account_catalog_supported, model_contexts_declaration, model_families_declaration,
        operation_query_supported,
    )

    row = {"id": harness_id, "model_families": "unread", **({"model_contexts": "unread"} if contexts else {})}
    result = {"items": [], "model_sources": [], "errors": [], "session_catalog": row}
    try:
        # Name the requested scope even when its engine does not answer. Routing and store validation stay
        # with execution_domain, which reads the same generation-pinned policy.
        if contexts and execution_domain.current() is not None:
            row["context_account_scope"] = "work"
        with (execution_domain.native_gateway(start_owned=False) if contexts else read_owned_gateway()) as gateway:
            try:
                operations = gateway.operations()
            except Exception:
                operations = []  # An engine without account-view support can still serve its native Auto catalog.
            # What the operation catalog declares about families is its own fact: a failed model read keeps it.
            row["model_families"] = model_families_declaration(operations)
            if contexts:
                row["model_contexts"] = model_contexts_declaration(operations)
            route = ("local_session" if not profile_id and row.get("model_contexts") == "declared"
                     and operation_query_supported(operations, method="GET", path=HARNESS_MODELS_PATH,
                                                   name="route", value="local_session") else "")
            row.update(_harness_models(gateway, harness_id, account_catalog_supported(operations, HARNESS_MODELS_PATH),
                                       profile_id, row["model_families"], row.get("model_contexts", ""), route))
            if row.get("model_catalog", {}).get("partial"):
                result["partial"] = True
    except Exception as exc:
        code = str(getattr(exc, "code", "catalog_unavailable"))
        row.update(models=[], models_error=code)
        # Work engine discovery errors can carry the administrator's descriptor path. Keep the typed cause.
        message = "Could not read the deployment's work engine catalog." if row.get("context_account_scope") else str(exc)
        result["errors"].append({"provider_id": "claudexor", "harness_id": harness_id, "code": code, "error": message})
    return result


def _attach_model_catalogs(gateway: Any, rows: List[Dict[str, Any]], operations: List[Any]) -> None:
    """Attach each visible harness's model list, asking for all of them at once.

    They are independent GETs over the gateway's one thread-safe client, like the
    fan-out in ``_read_status_payload``. A busy daemon answers every request late,
    so asked one after another the read paid that wait once per harness; asked
    together it pays it once. The pool is joined before any result is used, so
    every read ends while the client is open, and the rows are filled in catalog
    order. A refused read stays that row's ``models_error``; any other failure
    leaves the status read."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.claudexor_metadata import (
        HARNESS_MODELS_PATH, account_catalog_supported, model_families_declaration,
    )

    targets = [row for row in rows if row["id"]]
    if not targets:
        return
    per_account = account_catalog_supported(operations, HARNESS_MODELS_PATH)
    families = model_families_declaration(operations)
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        calls = [(row, pool.submit(_harness_models, gateway, row["id"], per_account, "", families)) for row in targets]
    for row, call in calls:
        try:
            row.update(call.result())
        except ClaudexorUnavailable as exc:  # the catalog's family declaration stays: only the model list failed
            row.update(models=[], models_error=exc.code, model_families=families)



def _facet_outcome(
    call: "Future", *, envelope: tuple = (), list_fields: tuple = (), check=None,
) -> tuple:
    """Classify ONE fanned-out read: (state, value, error).

    Independent by construction — a sibling's exception can never downgrade a
    facet whose own read landed, and the verdict does not depend on completion
    or consumption order (the pool has already joined when this runs).

    ``envelope`` names EVERY key the facet's own reader promises to deliver;
    all of them must be present for the body to count as the shape we asked
    for. This is not schema validation; it closes ONE reachable case, and TWO
    different bodies reach it. A NON-OBJECT body — null, a list, a string — is
    collapsed by the transport into an empty
    ``{}`` (both ``ClaudexorGateway.agent_capabilities`` and
    ``credential_profiles`` end in ``return body if isinstance(body, dict) else
    {}``), so it arrives here already looking like a legitimate empty answer. A
    body that IS an object but has drifted its keys is NOT touched by the
    transport and arrives intact. Either would otherwise be published as an
    AUTHORITATIVE empty — exactly the lie the read block exists to stop — and
    both land on the same verdict here. An envelope carrying none of its keys is
    a read that did not answer, not an account store that is empty. Quota requires
    its canonical ``snapshots`` member as an array while retaining the typed
    absences from that same evidence envelope. ``check`` is a facet's whole
    content rule and returns the typed code of a body it does not answer (the
    accounts roster: ``claudexor_passive.roster_error``).
    """
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        value = call.result()
    except ClaudexorUnavailable as exc:
        return (READ_FAILED, None, exc)
    if not isinstance(value, (dict, list)):
        return (READ_FAILED, None, None)
    if envelope and not (isinstance(value, dict) and all(key in value for key in envelope)):
        return (READ_FAILED, None, None)
    if list_fields and not all(isinstance(value.get(key), list) for key in list_fields):
        return (READ_FAILED, None, None)
    code = check(value) if check else ""
    return (READ_FAILED, None, code) if code else (READ_OK, value, None)


async def api_claudexor_status(request: Request) -> JSONResponse:
    """GET /api/claudexor/status[?include=models] — owned-daemon state plus the
    daemon's own account/quota/catalog truth. ``?view=quota`` reads only the
    passive quota and account roster. Read-only; never spawns."""
    include_models = "models" in str(request.query_params.get("include") or "")
    revision = account_read_revision()
    try:
        if request.query_params.get("view") == "quota":
            from ouroboros.gateway.claudexor_passive import await_quota_payload

            payload = await await_quota_payload(revision=revision, to_thread=asyncio.to_thread)
        else:
            payload = await asyncio.to_thread(_status_payload, include_models)
        # The await can resume after another client's PATCH/DELETE confirmation,
        # even when the worker thread finished before it. Serialize that response
        # only after the same consumption fence, with no process counter on wire.
        return JSONResponse(coherent_accounts(payload, revision))
    except Exception as exc:
        log.exception("api_claudexor_status failed")
        return json_error(f"{type(exc).__name__}: Claudexor status failed")


async def api_claudexor_wake(request: Request) -> JSONResponse:
    """POST /api/claudexor/wake — OWNER-initiated: start the owned daemon, then
    answer with the freshly read status.

    The status GET stays side-effect-free by contract (and by test), which is
    right for a 5s poll but leaves the panel's Refresh POWERLESS: the daemon is
    lazy, so an owner who just wants to SEE their accounts had to start a login
    job or a delegated run to wake it. Refresh and explicit Agents activation
    call this owner action; background polling and the status GET never do.

    Provisioning cost rides here honestly: a cold runtime install happens inside
    this request rather than behind a silent GET. Owner decision D8 (#844): the
    owner's explicit Refresh also releases the start-failure spawn latch, then
    makes its ONE ordinary ensure through the same funnel — a still-crashing
    engine re-latches, so each press costs one spawn, an explicit owner action.
    """
    from ouroboros.claudexor_daemon import ensure_owned_gateway, get_owned_daemon
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    def _wake() -> Dict[str, Any]:
        get_owned_daemon().clear_start_failure_latch(cleared_by="owner_wake")
        gateway = ensure_owned_gateway()
        gateway.close()
        return _status_payload(include_models=False, join=False)

    revision = account_read_revision()
    try:
        payload = await asyncio.to_thread(_wake)
        return JSONResponse(coherent_accounts(payload, revision))
    except ClaudexorUnavailable as exc:
        # Typed refusal (missing binary, foreign home, a daemon that never
        # published a descriptor): the panel keeps its rows and says why.
        return json_error(f"{exc.code}: {exc}", 503, code=exc.code)
    except Exception as exc:
        log.exception("api_claudexor_wake failed")
        return json_error(f"{type(exc).__name__}: Claudexor wake failed")


async def api_claudexor_restart(request: Request) -> JSONResponse:
    """GET/POST /api/claudexor/restart — the OWNER's Restart Claudexor (``claudexor_restart``).

    GET is the passive preview: the live runs a restart would end, counted as this
    Ouroboros's own and other programs', the serving engine and the checkout pin, and a
    typed warning when the pin is below the serving engine. It starts nothing.

    POST ``{token}`` restarts for the preview that token names, then answers the ``restart``
    receipt and the freshly read ``status`` beside it: the stop's own outcome and whether
    an engine answers again (a stopped engine that did not start is 200 with the reason,
    not an error that hides the stop). A preview that no longer holds is 409
    ``restart_preview_stale`` with the fresh ``preview``; nothing was stopped.
    """
    from ouroboros.claudexor_daemon import owned_config_dir
    from ouroboros.claudexor_restart import RestartRefused, restart_engine, restart_preview
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    def _restart(token: str) -> Dict[str, Any]:
        receipt = restart_engine(token)
        try:
            if receipt.get("stop") in ("stopped", "nothing_to_stop"):
                # Existing callers keep their Future; later GETs must not join it,
                # even when the restart's own status read fails.
                home = str(owned_config_dir())
                with _STATUS_LOCK:
                    for key in [key for key in _STATUS_IN_FLIGHT if key[0] == home]:
                        del _STATUS_IN_FLIGHT[key]
            status = _status_payload(include_models=False, join=False)
        except Exception as exc:  # the restart happened: its receipt is never answered as a refusal
            log.exception("api_claudexor_restart: the status read after the restart failed")
            status = {"error": f"{type(exc).__name__}: Claudexor status failed"}
        return {"status": status, "restart": receipt}

    try:
        if request.method == "GET":
            return JSONResponse(await asyncio.to_thread(restart_preview))
        body = await request_json_or(request, {})
        token = body.get("token") if isinstance(body, dict) else None
        if not isinstance(token, str) or not token:
            return json_error("token is required: the preview this restart was confirmed for", 400)
        revision = account_read_revision()
        answer = await asyncio.to_thread(_restart, token)
        if "reads" in answer["status"]:  # a status failure still keeps the restart receipt
            answer["status"] = coherent_accounts(answer["status"], revision)
        return JSONResponse(answer)
    except RestartRefused as exc:
        return json_error(str(exc), 409, code=exc.code, **({"preview": exc.preview} if exc.preview else {}))
    except ClaudexorUnavailable as exc:
        return json_error(f"{exc.code}: {exc}", 503, code=exc.code)
    except Exception as exc:
        log.exception("api_claudexor_restart failed (%s)", request.method)
        return json_error(f"{type(exc).__name__}: Claudexor restart failed")


def _build_login_request(harness: str, profile_id: str, transport: str,
                         login_flow: str, *, disclosure_native: bool = False) -> Dict[str, Any]:
    """The setup-job request body, honoring the engine's wire contract.

    Pure so the harness-specific transport rule is unit-testable without a
    daemon. The rule mirrors Claudexor's own setup-transport refinement, not
    Ouroboros policy: codex client_pty (the terminal-attach fallback) REQUIRES
    loginFlow=browser_redirect — device/app-server flows are daemon-owned and a
    client_pty job without it is a hard 400 — and loginFlow exists ONLY for
    codex, so it is never sent for another harness (that too is a 400).

    ``disclosure_native`` is the resolved request behavior: normally selected
    by per-harness ``setupLogin.mode``; only a legacy row with that key absent
    may derive it from _login_disclosure_native. True omits the transport so
    the engine hosts the flow and discloses the sign-in link through the
    snapshot overlay. False forces client_pty for non-codex legacy/external
    flows, whose copy-paste attach command is the demoted Advanced fallback.
    """
    request: Dict[str, Any] = {"harness": harness, "action": "login", "authRequest": "subscription"}
    if profile_id:
        request["profileId"] = profile_id
    if harness != "codex" and not transport and not disclosure_native:
        transport = "client_pty"
    if transport:
        request["transport"] = transport
    if harness == "codex" and transport == "client_pty":
        # This is a transport invariant, not a caller preference: device_auth
        # is daemon-owned and Claudexor rejects it on a client_pty job.
        login_flow = "browser_redirect"
    if login_flow and harness == "codex":
        request["loginFlow"] = login_flow
    return request


def _login_job_response(job: Dict[str, Any], **metadata: Any) -> Dict[str, Any]:
    """The ONE producer of the browser login-job success envelope
    (``ClaudexorLoginJobResponse``): exactly one top-level bare ``job``,
    operation metadata beside it, never another envelope nested under ``job``.

    Every operation that receives a BARE ``ControlSetupJob`` from the daemon
    (create, cancel, input, reconcile) wraps it here, once. The snapshot poll
    deliberately does NOT pass through this producer: the daemon's snapshot
    answer is ALREADY the canonical ``{job, cursor, sequence, deviceCode?}``
    envelope, and re-wrapping it produced issue #124's double ``job.job``.
    """
    out: Dict[str, Any] = {"job": job}
    out.update(metadata)
    return out






def _is_immediate_missing_cli_job(job: Dict[str, Any], harness: str) -> bool:
    """The engine's synchronous pre-command missing-program result, never prose matching."""
    return (isinstance(job, dict) and isinstance(job.get("jobId"), str) and bool(job["jobId"])
            and job.get("harness") == harness and job.get("action") == "login"
            and job.get("state") == "not_supported" and job.get("phase") == "completed"
            and isinstance(job.get("outcome"), dict) and job["outcome"].get("reason") == "not_supported"
            and "command" in job and job["command"] is None
            and job.get("authorization") is None and job.get("nativeCommand") is None)


_SETUP_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_ACTIVE_SETUP_STATES = ("queued", "running", "waiting_for_input")


def _active_login(gateway: Any, harness: str) -> Optional[Dict[str, Any]]:
    """What an untyped setup-create 409 may stand beside (#5499): the ONE current
    login job of this harness, read once from the same daemon. Two jobs, an
    unanswered read or any field outside the wire contract answer None, and the
    refusal stays exactly as received. A fact beside the refusal, not its proven
    cause; the engine's sentence is never parsed. A bound profile is the
    registry's own id (any nonempty one, hand-written rows included), kept
    verbatim to be shown escaped; only the job id ever reaches a path."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        jobs = gateway.active_login_jobs(harness, limit=2).get("jobs")
    except ClaudexorUnavailable:
        return None
    job = jobs[0] if isinstance(jobs, list) and len(jobs) == 1 and isinstance(jobs[0], dict) else {}
    job_id, profile, transport = job.get("jobId"), job.get("profileId"), job.get("transport", "daemon")
    if not (job.get("harness") == harness and job.get("action") == "login"
            and job.get("state") in _ACTIVE_SETUP_STATES and transport in ("daemon", "client_pty")
            and isinstance(job_id, str) and _SETUP_JOB_ID.fullmatch(job_id)
            and (profile is None or (isinstance(profile, str) and 0 < len(profile) <= 256
                                     and profile.isprintable()))):
        return None
    return {"job_id": job_id, "profile_id": profile, "transport": transport, "state": job["state"]}


def _login_create(body: Dict[str, Any]) -> Dict[str, Any]:
    from ouroboros.claudexor_daemon import (
        attach_login_command,
        attach_login_shell,
        ensure_owned_gateway,
        resolve_attach_login_argv,
    )
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    harness = str(body.get("harness") or "").strip()
    if not harness:
        raise ValueError("harness is required")
    profile_id = str(body.get("profile_id") or "").strip()
    transport = str(body.get("transport") or "").strip()
    if transport not in _LOGIN_TRANSPORTS:
        raise ValueError("transport must be omitted or 'client_pty' (the Terminal.app handoff transport is not offered)")
    login_flow = str(body.get("login_flow") or "").strip()
    explicit_external_transport = transport == "client_pty"
    # Provisioning moment: the FIRST login action is what spawns the owned
    # daemon (and thereby flips default discovery to it) — an owner action,
    # never a boot-time side effect.
    with ensure_owned_gateway() as gateway:
        # The current contract is per HARNESS and per HOST. Only an exact row
        # whose setupLogin key is genuinely absent may use the old global
        # operation signal. Explicit null delegates support to the typed
        # setup/profile admission; malformed current evidence authorizes no
        # profile/setup mutation.
        capability_state, setup_mode = _harness_setup_login(
            gateway.agent_capabilities(), harness)
        setup_login_source = "per_harness"
        if capability_state == _SETUP_LOGIN_NULL:
            # A current null is ambiguous while the vendor CLI is absent: the
            # authoritative setup-create boundary distinguishes an admitted
            # managed-login family from an unsupported harness before job
            # mutation. Keep an omitted transport omitted so that boundary,
            # and the one exact post-install retry, can recompute the real mode.
            setup_login_source = "setup_job_admission"
            disclosure_native = not explicit_external_transport
        elif capability_state == _SETUP_LOGIN_MALFORMED:
            raise ClaudexorUnavailable(
                "setup_login_capability_malformed",
                "the agent service did not publish a valid setup-login capability "
                f"for {harness}",
                status_code=503,
            )
        elif capability_state == _SETUP_LOGIN_OBJECT:
            if explicit_external_transport:
                # The card's explicit recovery action is allowed to select the
                # existing client_pty transport even when the host normally
                # supports in-app login. An omitted request still follows the
                # engine's exact per-harness mode below.
                disclosure_native = False
            else:
                transport = _SETUP_LOGIN_TRANSPORTS[setup_mode]
                disclosure_native = setup_mode == "in_app"
        else:
            setup_login_source = "legacy_global_operation"
            if explicit_external_transport:
                disclosure_native = False
            else:
                try:
                    disclosure_native = _login_disclosure_native(gateway.operations())
                except Exception:
                    log.debug("legacy operations catalog read failed; using attach fallback", exc_info=True)
                    disclosure_native = False
        request_body = _build_login_request(
            harness, profile_id, transport, login_flow,
            disclosure_native=disclosure_native)
        attach_argv: list[str] = []
        if request_body.get("transport") == "client_pty":
            # Preflight BEFORE profile registration or setup-job creation. An
            # old serving probe has no setup_attach role; returning a missing
            # command after creating its client_pty job would strand that job.
            # Preserve this one exact argv through creation so a staged pin or
            # concurrent next-spawn selection can never change the command.
            handshake = gateway.handshake()
            engine = handshake.get("engine") if isinstance(handshake, dict) else None
            try:
                attach_argv = resolve_attach_login_argv(engine)
            except ClaudexorUnavailable as exc:
                exc.login_create_verdict = True
                raise
        if profile_id:
            try:
                gateway.create_credential_profile(harness, profile_id)
            except ClaudexorUnavailable as exc:
                if exc.code == "credential_profile_exists":
                    pass
                elif (int(getattr(exc, "status_code", 0) or 0) == 409
                      and exc.code in _UNTYPED_CONFLICT_CODES):
                    # Claudexor 3.6.0 did not have the typed duplicate code.
                    # Its generic conflict is idempotent only after the daemon's
                    # exact read proves this same harness/profile row exists.
                    try:
                        exists = _credential_profile_registered(
                            gateway.credential_profiles(), harness, profile_id)
                    except Exception:
                        exists = False
                    if not exists:
                        exc.login_profile_verdict = True
                        raise
                else:
                    # Validation/conflict failures are daemon verdicts and keep
                    # their status/code/actions at the browser boundary. A 5xx
                    # or transport failure still becomes the proxy's honest 503.
                    exc.login_profile_verdict = True
                    raise
            else:  # a new account: the revision moves and the subscription census reads again
                _account_changed(harness, profile_id, True)

        def _create() -> Dict[str, Any]:
            try:
                return gateway.setup_job_create(request_body)
            except ClaudexorUnavailable as exc:
                # Mark WHERE the daemon answered: only a 400 from the job CREATE
                # is a verdict about the requested login shape (the pass-through
                # the endpoint forwards). A handshake or discovery 400 earlier in
                # this block is engine/protocol trouble and stays the honest 503.
                exc.login_create_verdict = True
                if (int(getattr(exc, "status_code", 0) or 0) == 409
                        and exc.code in _UNTYPED_CONFLICT_CODES):
                    exc.login_active = _active_login(gateway, harness)
                raise

        job = _create()
        # Only the first structural pre-command refusal can install, once.
        # A second refusal is returned; Connect never repairs a failed login.
        from ouroboros.harness_maintenance import install_for_connect

        if _is_immediate_missing_cli_job(job, harness):
            try:
                install_for_connect(harness)
            except ClaudexorUnavailable as exc:
                exc.maintenance_verdict = True
                raise
            job = _create()
    job_id = str(job.get("id") or job.get("jobId") or "")
    metadata: Dict[str, Any] = {
        "job_id": job_id,
        "disclosure_native": disclosure_native,
        "setup_login_source": setup_login_source,
    }
    if request_body.get("transport") == "client_pty" and job_id:
        # The fallback card's copy-paste command, run OUTSIDE this UI. Read
        # from the REQUEST actually sent (the non-codex default is forced
        # inside the builder, not in the caller's local variable).
        metadata["attach_command"] = attach_login_command(job_id, argv=attach_argv)
        metadata["attach_shell"] = attach_login_shell()
    return _login_seen(_login_job_response(job, **metadata))


async def api_claudexor_login(request: Request) -> JSONResponse:
    """POST /api/claudexor/login — create one login job on the owned daemon."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    body: Dict[str, Any] = await request_json_or(request, {})
    try:
        return JSONResponse(await asyncio.to_thread(_login_create, dict(body or {})))
    except ValueError as exc:
        return json_error(str(exc), 400)
    except ClaudexorUnavailable as exc:
        if getattr(exc, "maintenance_verdict", False):
            from ouroboros.harness_maintenance import maintenance_problem
            status, payload = maintenance_problem(exc)
            problem = payload["error"]
            extra = {key: problem[key] for key in ("code", "context", "retryable") if key in problem}
            if exc.required_actions:
                extra["required_actions"] = list(exc.required_actions)
            return json_error(problem.get("message", str(exc)), status, **extra)
        status = int(getattr(exc, "status_code", 0) or 0)
        profile_verdict = bool(getattr(exc, "login_profile_verdict", False))
        create_verdict = bool(getattr(exc, "login_create_verdict", False))
        create_problem = create_verdict and (
            status in (400, 409)
            or (status == 503 and exc.code in _TERMINAL_TRANSPORT_ERROR_CODES)
        )
        if profile_verdict or create_problem:
            # The daemon ANSWERED and refused either profile registration or
            # setup creation. Preserve profile-create 4xx verdicts — including
            # a typed required-profile action and non-idempotent conflicts —
            # instead of collapsing them to daemon unavailability. Setup-job
            # create keeps its frozen 400/409 plus retryable 503 boundary. Pass
            # status, stable code and the engine's own message through in the
            # frozen problem envelope
            # (``ClaudexorLoginJobProblem``). Transport/discovery failure
            # before this marked create stage and other daemon 5xx — unproven,
            # not verdicts — stay this proxy's honest generic 503.
            extra: Dict[str, Any] = {"code": exc.code}
            actions = tuple(getattr(exc, "required_actions", ()) or ())
            if actions:
                extra["required_actions"] = list(actions)
            if getattr(exc, "login_active", None):
                # The one current login of the harness beside an untyped create
                # 409, so the card can show and offer to finish or cancel it.
                extra["context"] = {"active_login": exc.login_active}
            browser_status = status if 400 <= status < 500 else 503
            return json_error(str(exc), browser_status, **extra)
        return json_error(f"{exc.code}: {exc}", 503)
    except Exception as exc:
        log.exception("api_claudexor_login failed")
        return json_error(f"{type(exc).__name__}: Claudexor login failed")


def _login_job_call(job_id: str, op: str, value: str = "") -> Dict[str, Any]:
    """The one internal job-operation dispatcher: EXPLICIT ``op``, never the
    HTTP method or path spelling, decides what runs. Both job-scoped handlers
    call it, so the browser envelope has one producer per shape: snapshot is
    the daemon's canonical envelope VERBATIM (no re-wrap — issue #124 — and no
    poll-time ``attach_command``: the card deliberately trusts attach metadata
    only from create); every bare-job answer is wrapped exactly once by
    ``_login_job_response``."""
    from ouroboros.claudexor_daemon import owned_config_dir
    from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable, discover_daemon_at

    endpoint = discover_daemon_at(owned_config_dir())
    with ClaudexorGateway(endpoint) as gateway:
        gateway.handshake()
        try:
            answer = gateway.setup_job_call(job_id, op, value=value)
        except ClaudexorUnavailable as exc:
            if op != "input" and exc.status_code in (404, 410):
                # Missing record, not proof of sign-in or process exit. Fence the next account check anyway.
                _advance_accounts_revision()
            raise
    if op == "snapshot":
        return _login_seen(answer)
    if op == "input":
        return _login_seen(_login_job_response(answer, ok=True))
    return _login_seen(_login_job_response(answer))


def _login_job_problem(exc: Any, op: str) -> JSONResponse:
    """Translate one typed daemon refusal into the browser problem envelope
    (``ClaudexorLoginJobProblem``): required ``error``, optional stable
    ``code``, optional bounded ``required_actions``.

    The daemon's own job VERDICTS pass through with their status instead of
    being rewritten as 503: 404/410 mean the job is no longer available —
    an answer about the JOB record, never about the login outcome or the old
    process (#151 collapsed these to 503, making the client's already-gone
    branch unreachable). 409 is OPERATION-SCOPED, never blanket: input keeps
    its existing typed conflicts, and reconcile passes the engine's typed
    refusal through — ``setup_termination_unconfirmed`` plus its
    ``requiredActions`` continuation (``retry_setup_reconciliation``). A 409
    on poll or cancel has no typed client branch, so it stays the proxy's
    503 rather than acquiring a new passthrough. Input also keeps its
    operation-scoped 404 downgrade: ITS 404 means "this engine does not
    accept sign-in codes for this job", a capability fact, not job absence,
    so it stays the distinct ``input_not_supported`` code. Everything else —
    transport failure, daemon 5xx — is this proxy's honest 503: unproven,
    not a verdict.
    """
    status = int(getattr(exc, "status_code", 0) or 0)
    if op == "input":
        if status == 404:
            return json_error(
                "This engine does not accept sign-in codes for this job "
                "(input route not available)", 404, code="input_not_supported")
        if status == 409:
            # The engine's TYPED input conflicts ride through verbatim —
            # setup_input_not_applicable (the callback already completed; no
            # code needed) and setup_input_already_submitted (a repeat the
            # server refused). Answers, not failures: the card maps the code
            # to friendly copy.
            return json_error(str(exc), 409, code=exc.code)
    elif status in (404, 410) or (status == 409 and op == "reconcile"):
        extra: Dict[str, Any] = {"code": exc.code}
        actions = tuple(getattr(exc, "required_actions", ()) or ())
        if actions:
            extra["required_actions"] = list(actions)
        return json_error(str(exc), status, **extra)
    return json_error(f"{exc.code}: {exc}", 503)


async def api_claudexor_login_job(request: Request) -> JSONResponse:
    """The job-scoped login proxy — one endpoint, three verbs:

    - ``GET /api/claudexor/login/{job_id}`` — poll: the daemon's snapshot
      envelope verbatim; it carries the transient disclosure (device code /
      oauth_url) at the ENVELOPE level when the flow has one.
    - ``DELETE /api/claudexor/login/{job_id}`` — the card's cancel action;
      the answer body carries the resulting job so the client can tell a
      confirmed terminal state from ``termination_unconfirmed`` custody.
    - ``POST /api/claudexor/login/{job_id}/input`` — forward ONE line of user
      input (the claude OAuth paste-code) to the engine's setup-job input
      route. The value rides through and is never logged or stored here.
      Capability degradation is TYPED: an engine that predates the input
      route (or no longer knows the job) answers 404, which comes back as
      ``code=input_not_supported`` so the card can fall back to the Advanced
      attach affordance instead of showing a raw error.
    """
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    job_id = str(request.path_params.get("job_id") or "").strip()
    if not job_id:
        return json_error("job_id is required", 400)
    is_input = request.method == "POST"
    value = ""
    if is_input:
        # STRICT, and strict in the proxy sense: a JSON OBJECT carrying a
        # `value` that is ALREADY a string of the length the engine accepts.
        # Nothing is coerced (`str(123)` is not a sign-in code) and nothing is
        # rewritten — an edge that trims decides for the engine what the user
        # typed, and a length check on the trimmed form is not the check the
        # engine performs. A non-object body is refused here rather than
        # raising an AttributeError one line later.
        body: Any = await request_json_or(request, {})
        raw = body.get("value") if isinstance(body, dict) else None
        if not isinstance(raw, str) or not raw:
            return json_error("value is required (a non-empty JSON string)", 400)
        if len(raw) > 1024:
            # The engine's ControlSetupJobInputRequest caps the value at 1024
            # chars; refuse at this edge with the same bar (a paste-code is
            # one short line — an oversized body is a caller bug).
            return json_error("value is implausibly long for a sign-in code", 400)
        value = raw
    op = "input" if is_input else ("cancel" if request.method == "DELETE" else "snapshot")
    try:
        return JSONResponse(await asyncio.to_thread(_login_job_call, job_id, op, value))
    except ClaudexorUnavailable as exc:
        return _login_job_problem(exc, op)
    except Exception as exc:
        log.exception("api_claudexor_login_job failed (%s)", op)
        return json_error(f"{type(exc).__name__}: Claudexor login job {op} failed")


async def api_claudexor_login_job_reconcile(request: Request) -> JSONResponse:
    """POST /api/claudexor/login/{job_id}/reconcile — the SIXTH thin proxy:
    ask the daemon to prove an unconfirmed termination's process group empty
    (``POST /v2/setup/jobs/:id/reconcile``).

    Its own handler because its body contract differs from the sibling POST
    (/input requires a value; reconcile takes none), but the operation runs
    through the same explicit-op dispatcher — the path spelling is routing,
    never the state authority. Success returns the reconciled job in the one
    browser envelope; an unprovable termination comes back as the daemon's
    409 ``setup_termination_unconfirmed`` with ``required_actions`` naming
    the retry continuation. The check itself never creates a login (owner
    decision 1A: the reconciled face offers a separate explicit retry).
    """
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    job_id = str(request.path_params.get("job_id") or "").strip()
    if not job_id:
        return json_error("job_id is required", 400)
    try:
        return JSONResponse(await asyncio.to_thread(_login_job_call, job_id, "reconcile"))
    except ClaudexorUnavailable as exc:
        return _login_job_problem(exc, "reconcile")
    except Exception as exc:
        log.exception("api_claudexor_login_job_reconcile failed")
        return json_error(f"{type(exc).__name__}: Claudexor login job reconcile failed")


def _remove_credential_profile(harness: str, profile_id: str) -> Dict[str, Any]:
    from ouroboros.claudexor_daemon import owned_config_dir
    from ouroboros.gateways.claudexor import ClaudexorGateway, discover_daemon_at

    home = owned_config_dir()
    with _ACCOUNT_WRITE_LOCK:
        endpoint = discover_daemon_at(home)
        with ClaudexorGateway(endpoint) as gateway:
            gateway.handshake()
            receipt = gateway.delete_credential_profile(harness, profile_id)
        _account_changed(harness, profile_id, home=str(home))
    return receipt


def _update_credential_profile(harness: str, profile_id: str, enabled: bool) -> Dict[str, Any]:
    from ouroboros.claudexor_daemon import owned_config_dir
    from ouroboros.gateways.claudexor import ClaudexorGateway, discover_daemon_at

    home = owned_config_dir()
    with _ACCOUNT_WRITE_LOCK:
        endpoint = discover_daemon_at(home)
        with ClaudexorGateway(endpoint) as gateway:
            gateway.handshake()
            gateway.update_credential_profile(harness, profile_id, enabled=enabled)
        _account_changed(harness, profile_id, enabled, home=str(home))
    return {"ok": True, "harness": harness, "profile_id": profile_id, "enabled": bool(enabled)}


async def api_claudexor_credential_profile(request: Request) -> JSONResponse:
    """DELETE|PATCH /api/claudexor/credential-profiles/{harness}/{profile_id}.

    Two thin proxies on one route, same rule as their siblings: the daemon
    owns the account record. DELETE asks the engine to forget one named
    account (``DELETE /v2/credential-profiles/:harness/:profileId``) — nothing
    here touches a vendor credential file. PATCH is the Enabled toggle
    (``PATCH /v2/credential-profiles/:harness/:profileId`` with the engine's
    own strict ``{enabled}`` body): whether this account participates in the
    engine's rotation pool. The refusal, in both cases, is the answer.
    """
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    harness = str(request.path_params.get("harness") or "").strip()
    profile_id = str(request.path_params.get("profile_id") or "").strip()
    if not harness or not profile_id:
        return json_error("harness and profile_id are required", 400)
    is_update = request.method == "PATCH"
    if is_update:
        # STRICT in the proxy sense, mirroring the engine's own
        # ControlCredentialProfileUpdateRequest: one JSON object with one
        # BOOLEAN `enabled`. Nothing is coerced — a "true" string is a caller
        # bug the engine would refuse anyway, and rewriting it here would
        # decide for the engine what the caller meant.
        body: Any = await request_json_or(request, {})
        enabled = body.get("enabled") if isinstance(body, dict) else None
        if not isinstance(enabled, bool):
            return json_error("enabled is required (a JSON boolean)", 400)
    try:
        if is_update:
            return JSONResponse(
                await asyncio.to_thread(_update_credential_profile, harness, profile_id, enabled))
        return JSONResponse(
            await asyncio.to_thread(_remove_credential_profile, harness, profile_id))
    except ClaudexorUnavailable as exc:
        return json_error(f"{exc.code}: {exc}", 503)
    except Exception as exc:
        log.exception("api_claudexor_credential_profile failed (%s)", request.method)
        return json_error(f"{type(exc).__name__}: Claudexor account "
                          f"{'update' if is_update else 'removal'} failed")


__all__ = [
    "api_claudexor_credential_profile",
    "api_claudexor_login",
    "api_claudexor_login_job",
    "api_claudexor_login_job_reconcile",
    "api_claudexor_restart",
    "api_claudexor_status",
    "api_claudexor_wake",
]
