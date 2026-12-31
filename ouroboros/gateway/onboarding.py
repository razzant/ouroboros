"""Atomic onboarding completion — ONE owner-scoped save (D-8).

``POST /api/onboarding/complete`` is the single ordered settings transaction.
Separate provider/runtime-mode saves could leave half-configured installs and
could not atomically include subscription presets.

1. re-prove FRESH-INSTALL status server-side — a browser boolean is a request,
   never an authority;
2. validate the wizard payload through the SHARED setup validator; a pending
   subscription draft is completed from exact model transport discovery;
3. apply the ordinary provider normalization before compiling task routes;
4. compile truthful API/local task actors with zero daemon reads, or read ONE
   fresh Claudexor snapshot when subscriptions were declared;
5. validate an owner-edited ``OUROBOROS_SUBAGENTS`` object without replacing
   its rows; a generated catalog nobody marked gains the factory reviewer rows;
6. persist settings + runtime mode + safety default + actor fingerprint/source
   receipt in one write. Recheck eligibility, saved agents, engines and
   the draft's tier read under the settings lock;
7. only then start the supervisor.

A failed read saves nothing. After a verified account read the owner can retry or
leave the named programs out of the proposal (``skipSubscriptionPresetsFor``).
``skipSubscriptionPresets`` still works without the daemon. A temporary catalog
failure must never silently remove a reviewer or install a guessed model.
"""

from __future__ import annotations

import asyncio
import json
import threading
import concurrent.futures
import logging
import uuid
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.client_surface import normalize_client_surface
from ouroboros.configured_subagents import (
    SOURCE_CONFIGURED,
    SOURCE_ONBOARDING_DEFAULT,
    SUBAGENTS_SETTING,
    ConfiguredSubagents,
    configured_subagents_dict,
    configured_subagents_fingerprint,
    normalize_configured_subagents,
    roster_save_error,
    serialize_configured_subagents,
)

from ouroboros.gateway.owner_settings import (
    BindingRefused,
    CommitBoundary,
    DecidedSettings,
    SettingsChangedElsewhere,
    SettingsDocumentUnreadable,
    SettingsPreconditionFailed,
    _owner_audit,
    _owner_write_settings,
    post_commit_failure_response,
    read_retained_tiers,
    settings_document_digest,
    SettingsDocumentBusy,
    settings_document_mutation,
    month_refusal,
    setting_token_matches,
    settings_in_place_of,
    settings_write_refusal,
    settle_month,
    unsaved_error,
)
from ouroboros.gateway._helpers import request_drive_root
from ouroboros.gateway.claudexor_passive import ACCOUNT_MODEL_UNSUPPORTED
from ouroboros.gateway.onboarding_host import offer_first_restart, recorded_attempt
from ouroboros.gateway.secret_rows import LaunchRowsChanged, authored_list, typed_connection_secret_fields
from ouroboros.provider_models import CONNECTIONS_KEY
from ouroboros.remote_placement import AGENT_FAST, AGENT_REVISIONS, PLACEMENT_KEYS, agent_catalog_view
from ouroboros.server_runtime import (
    apply_runtime_provider_defaults, has_startup_ready_provider, local_fallback_only, provider_slot_proposals,
    subscription_slot_defaults,
)
from ouroboros.settings_scales import LOCAL_FALLBACK_ONLY_KEY
from ouroboros.settings_integrity import operator_variables, skill_environ, skill_settings
from ouroboros.skill_sources import moved_source_tokens
from ouroboros.skill_starter import (
    RESET_SELECTION_SETTING, after_onboarding, onboarding_skill_choices, reset_claim_refusal,
    reset_selection_for_completion,
)
from ouroboros.settings_setup_contract import (
    BUDGET_TIMEZONE_KEY, CONNECTIONS_READ_FIELD, GENERATED_SUBAGENTS_FIELD, LEFT_OUT_FIELD, MONTHLY_BUDGET_KEY,
    ONBOARDING_COMPLETED_KEY, SURFACE_FIELD, TIERS_READ_FIELD, completion_facts, draft_local_model, draft_routing_mode,
    parse_completion_attempt, parse_subscription_intent, setup_tier_read_token, validate_setup_choices,
)
from ouroboros.subscription_install_presets import (
    PRESET_HARNESSES,
    PRESET_MARKER_KEY,
    REVIEWER_PRESET_HARNESSES,
    HarnessDiscovery,
    SubscriptionInstallPreset,
    compile_install_preset,
)

if TYPE_CHECKING:
    from ouroboros.gateway.client_contracts import OnboardingProgramFailure

log = logging.getLogger(__name__)

# Shared with older pages. An account may have been removed since the page read
# it, and retry alone cannot fix a missing model. Only the detail names a cause.
PRESET_UNVERIFIED_MESSAGE = (
    "I could not set up my helpers, and nothing was saved. The detail below says why. "
    "You can go on without helpers, or fix the cause — where it names one — and try again."
)


@dataclass(frozen=True)
class PresetFailure:
    """Why the preset step could not run. Typed, and never half-applied."""

    code: str
    detail: str
    programs: Tuple[OnboardingProgramFailure, ...] = ()
    can_exclude: bool = False

    @classmethod
    def named(cls, failures: Sequence[OnboardingProgramFailure], *, can_exclude: bool = False) -> "PresetFailure":
        programs = tuple(sorted(failures, key=lambda item: PRESET_HARNESSES.index(item["harness"])))
        code = "models_unavailable" if any(p["reason"] != "incompatible" for p in programs) else "model_not_in_discovery"
        return cls(code, " ".join(p["detail"] for p in programs), programs, can_exclude)

    def as_response(self, *, preview: bool = False, recovering: bool = False) -> JSONResponse:
        if self.code == "main_without_row":  # Skipping subscriptions cannot make this route fit an agent row.
            return unsaved_error(self.detail, 400, code="invalid_onboarding_settings")
        facts = {"programs": self.programs, "can_exclude": self.can_exclude} if self.programs else {}
        if preview:
            facts["diagnostics"] = [{"code": self.code, "message": self.detail}]
        if self.code == "main_without_access":
            # Preserve the initial Preview's opt-out flag. Neither recovery nor
            # Start can fix a missing Main by skipping agent defaults.
            return unsaved_error("Choose a Main model with access. Nothing was saved.", 503,
                                 code=self.code, detail=self.detail, can_skip=preview and not recovering, **facts)
        return unsaved_error(
            PRESET_UNVERIFIED_MESSAGE, 503, code=self.code, detail=self.detail, can_skip=True, **facts,
        )


# ---------------------------------------------------------------------------
# Reading the live account/model snapshot (the ONE Claudexor read).
# ---------------------------------------------------------------------------


# A subscription seat requires a vendor session. Counting an API credential
# could charge a key for work the owner intended the subscription to cover.
_SUBSCRIPTION_CREDENTIAL_KINDS = frozenset({"config_dir_login", "oauth_token"})
# Harness rows the engine will not run at all. Anything else it publishes
# (``ok``, ``degraded``) stays admissible: degradation is the engine's business,
# and a preset seat still resolves against the models it discovered.
_UNRUNNABLE_HARNESS_STATUS = frozenset({"unavailable"})


def _discovery_rows(harnesses: Any) -> Dict[str, Dict[str, Any]]:
    return {
        str(row.get("id") or ""): row
        for row in (harnesses or [])
        if isinstance(row, dict) and str(row.get("id") or "")
    }


def _profile_index(profiles: Any) -> Dict[Tuple[str, str], Dict[str, Any]]:
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for wrapper in (profiles or []):
        if not isinstance(wrapper, dict):
            continue
        profile = wrapper.get("profile")
        if not isinstance(profile, dict):
            continue
        key = (str(profile.get("harness_id") or ""), str(profile.get("profile_id") or ""))
        index[key] = wrapper
    return index


def _profile_seat_verdict(
    harness: str, profile_id: str, profiles: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[bool, str]:
    """Is this named credential profile a SUBSCRIPTION seat? Durable facts only:
    credential kind, enabled, the doctor probe's presence verdict and vendor
    verification. None of them is a quota reading."""
    wrapper = profiles.get((harness, profile_id))
    if wrapper is None:
        return False, f"the engine names account {profile_id!r}, which it does not list"
    profile = wrapper.get("profile") if isinstance(wrapper.get("profile"), dict) else {}
    status = wrapper.get("status") if isinstance(wrapper.get("status"), dict) else {}
    credential_kind = str(profile.get("credential_kind") or "")
    if credential_kind not in _SUBSCRIPTION_CREDENTIAL_KINDS:
        return False, (f"account {profile_id!r} is an API credential "
                       f"({credential_kind or 'kind not reported'}), not a subscription")
    if not profile.get("enabled"):
        return False, f"account {profile_id!r} is disabled"
    availability = str(status.get("availability") or "")
    if availability and availability != "available":
        return False, f"account {profile_id!r} is {availability}"
    if str(status.get("verification") or "") != "passed":
        return False, f"account {profile_id!r} has not verified"
    return True, f"account {profile_id!r} ({credential_kind})"


def _next_up_verdict(
    harness: str, next_up: Dict[str, Any],
    profiles: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[bool, str]:
    """Would the engine's next unpinned run use a subscription? Only ``profile``
    can vouch for one (§L.1). A retired ``native`` or an unknown verdict still
    leaves the caller to check for configured seats."""
    kind = str(next_up.get("kind") or "")
    if kind == "none":
        return False, str(next_up.get("reason") or "the engine has nothing routable for it")
    if kind == "api_key_route":
        # The pool union's explicit API-key verdict (Q2=A: allowed under
        # auth_preference=auto, disclosed) — a maintained route, never a seat.
        return False, "an unpinned run would route through an API key, not a subscription"
    if kind == "profile":
        return _profile_seat_verdict(harness, str(next_up.get("profileId") or ""), profiles)
    return False, f"the engine reports an unknown routing state {kind or 'none given'!r}"


def _configured_subscription_seat(
    harness: str, profiles: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[bool, str]:
    """Look for a present, enabled, verified subscription. Claudexor's
    ``next_up`` accounts for current quota (INV-135). Using that alone for a
    one-time preset would permanently drop a reviewer whose window was spent
    at setup. That reviewer waits for capacity and never switches to an API key."""
    for (row_harness, profile_id) in sorted(profiles):
        if row_harness != harness:
            continue
        ok, evidence = _profile_seat_verdict(harness, profile_id, profiles)
        if ok:
            return True, evidence
    return False, ""


def subscription_routable_harnesses(
    snapshot: Dict[str, Any],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """``(routable, refused)`` — which preset harnesses have a subscription the
    engine can run on, and why the others do not.

    An account being SIGNED IN is not the question, and neither is "would a run
    start this second". A once-only install-time decision needs the DURABLE one:
    the harness row must be enabled, and a named subscription seat must be
    configured for it; its own doctor probe vouches it even on a structurally
    unavailable row (a harness with no default credential store, agy/Claudexor
    INV-135). The engine's pool verdict answers first, because when it does
    say yes the receipt records the seat a real run would take; when it says no,
    a configured seat still counts and the refusal is recorded as a capacity
    note. Everything the verdict rests on comes from the engine.

    Profiles own account facts and ``accountPools: [{harness_id, next_up}]``
    owns routing facts (frozen contract §L); routing is NEVER re-derived from
    the profile list. A harness without a pool row publishes no authority here.
    A pre-unified roster never reaches this reader: the status read refuses it
    as ``account_model_unsupported`` and an old client's ``harnessAccounts``
    carrier is not read."""
    routable: Dict[str, str] = {}
    refused: Dict[str, str] = {}
    rows = _discovery_rows(snapshot.get("harnesses"))
    payload = snapshot.get("profiles") if isinstance(snapshot.get("profiles"), dict) else {}
    profiles = _profile_index(payload.get("profiles"))
    pools = {
        str(row.get("harness_id") or ""): row.get("next_up")
        for row in (payload.get("accountPools") or [])
        if isinstance(row, dict) and isinstance(row.get("next_up"), dict)
    }
    for harness in PRESET_HARNESSES:
        next_up = pools.get(harness)
        if next_up is None:
            continue  # the engine publishes no accounts authority for it: silent absence
        row = rows.get(harness)
        if row is None:
            refused[harness] = "the engine does not list this harness"
            continue
        if not row.get("enabled"):
            refused[harness] = "the engine has this harness disabled"
            continue
        status = str(row.get("status") or "")
        # A harness-level "unavailable" is not an outright refusal: an engine
        # whose harness has NO default credential store (agy — Claudexor
        # INV-135) reports the harness row STRUCTURALLY unavailable while its
        # named profiles run fine, and their per-profile doctor probes are the
        # runnability proof the harness row cannot give.
        unrunnable = status in _UNRUNNABLE_HARNESS_STATUS
        ok, evidence = _next_up_verdict(harness, next_up, profiles)
        if ok:
            routable[harness] = evidence if not unrunnable else (
                f"{evidence} (the harness row reads {status}: it has no default "
                "credential store, and the named-profile probe vouches the seat)")
            continue
        seated, seat = _configured_subscription_seat(harness, profiles)
        if seated:
            # "No capacity" wording is reserved for genuine temporary
            # exhaustion; a structurally unavailable row (no default
            # credential store) discloses the structural cause instead.
            routable[harness] = (
                f"{seat} (the harness row reads {status}: it has no default "
                f"credential store, and the named-profile probe vouches the seat; {evidence})"
                if unrunnable else f"{seat}; no capacity right now ({evidence})")
        elif unrunnable:
            refused[harness] = f"the engine reports it {status}"
        else:
            refused[harness] = evidence
    return routable, refused


def _unread(snapshot: Dict[str, Any], *, catalog: bool = True) -> Optional[PresetFailure]:
    """Why the snapshot is no current read of the accounts (and, with ``catalog``, of the programs)."""
    daemon = snapshot.get("daemon") if isinstance(snapshot, dict) else None
    state = str((daemon or {}).get("state") or "")
    if state != "running":
        return PresetFailure(
            "daemon_unavailable",
            f"The agent engine is {state or 'not running'}"
            + (f" ({(daemon or {}).get('last_error')})" if (daemon or {}).get("last_error") else ""),
        )
    facets = snapshot.get("facets") if isinstance(snapshot.get("facets"), dict) else {}
    reads = snapshot.get("reads") or {}
    if (reads.get("accounts") != "ok"
            and (facets.get("accounts") or {}).get("error") == ACCOUNT_MODEL_UNSUPPORTED):
        engine = str((daemon or {}).get("engine_version") or "")
        return PresetFailure(
            ACCOUNT_MODEL_UNSUPPORTED,
            f"{f'Claudexor {engine}' if engine else 'This Claudexor'} keeps accounts in an older format "
            "that this version of Ouroboros no longer reads; agent defaults need a newer Claudexor.",
        )
    for facet, what in (("accounts", "accounts"), *((("catalog", "programs"),) if catalog else ())):
        evidence = facets.get(facet) or {}
        if reads.get(facet) != "ok" or evidence.get("stale") or evidence.get("error"):
            return PresetFailure("daemon_unavailable", f"The agent engine is running, but its {what} were not read "
                                 "just now. Try again in a moment.")
    return None


def verified_harness_discoveries(
    snapshot: Dict[str, Any],
    *,
    required_models_for: Optional[set[str]] = None,
    left_out: Collection[str] = (),
    targets: Optional[Mapping[str, set[str]]] = None,
) -> Tuple[Tuple[HarnessDiscovery, ...], Optional[PresetFailure]]:
    """Only a current roster can name a program. With a named failure the other
    discoveries are usable solely to check what the owner could keep."""
    if (failure := _unread(snapshot)) is not None:
        return (), failure
    routable, refused = subscription_routable_harnesses(snapshot)
    rows = _discovery_rows(snapshot.get("harnesses"))
    roster = snapshot.get("profiles") if isinstance(snapshot.get("profiles"), dict) else {}
    profiles = _profile_index(roster.get("profiles"))
    included = [h for h in PRESET_HARNESSES if h not in left_out]
    wanted = [h for h in included if h in routable]
    targets = targets or {}
    missing = sorted(targets.keys() - set(wanted))
    if missing:
        return (), PresetFailure("no_verified_account", f"Could not verify a subscription for {', '.join(missing)}. "
                                 "Check Accounts and try again to refresh the agents.")
    if not wanted:
        detail = "; ".join(f"{harness}: {reason}" for harness, reason in sorted(refused.items()) if harness in included)
        return (), PresetFailure(
            "no_verified_account",
            "The engine can run no subscription session" + (f" for {', '.join(included)}" if included else "")
            + "." + (f" {detail}" if detail else ""),
        )
    discoveries: List[HarnessDiscovery] = []
    failed: List[OnboardingProgramFailure] = []
    required = set(wanted) if required_models_for is None else required_models_for.union(targets)
    for harness in wanted:
        row = rows.get(harness) or {}
        if row.get("models_error") and harness in required:
            failed.append({"harness": harness, "reason": "unreadable",
                           "detail": f"Model discovery for {harness} failed: {row['models_error']}"})
            continue
        listed = [model for model in row.get("models") or [] if isinstance(model, dict) and str(model.get("id") or "")]
        # A spent window changes no seat, and a flat catalog names no account to check (ARCHITECTURE §2).
        verdicts = [(True, "") if not model.get("credential_profile_id")
                    else _profile_seat_verdict(harness, str(model["credential_profile_id"]), profiles) for model in listed]
        model_ids = tuple(str(model["id"]) for model, (ok, _why) in zip(listed, verdicts) if ok)
        if not model_ids and harness in required:
            # The flat model list drops accounts whose catalog could not be read.
            if any(a.get("catalog") is None and a.get("problem")
                   and _profile_seat_verdict(harness, str(a.get("credentialProfileId") or ""), profiles)[0]
                   for a in (row.get("model_catalog") or {}).get("accounts") or () if isinstance(a, dict)):
                failed.append({"harness": harness, "reason": "unreadable",
                               "detail": f"Could not read the {harness} subscription catalog."})
                continue
            why = "; ".join(dict.fromkeys(why for ok, why in verdicts if not ok))
            failed.append({"harness": harness, "reason": "empty",
                           "detail": f"No {harness} subscription account lists a model: {why}."
                           if listed else f"The engine listed no models for {harness}."})
            continue
        if lost := sorted(targets.get(harness, set()).difference(model_ids)):
            failed.append({"harness": harness, "reason": "incompatible",
                           "detail": f"{harness} no longer lists {', '.join(lost)} on a verified subscription. "
                                     "Try again to refresh the agents."})
            continue
        discoveries.append(HarnessDiscovery(harness_id=harness, model_ids=model_ids))
    return tuple(discoveries), PresetFailure.named(failed) if failed else None


def _harness_capability(snapshot: Dict[str, Any], connected: Sequence[str]) -> Dict[str, Any]:
    """Disclosure-only evidence recorded in the receipt (never a gate)."""
    rows = _discovery_rows(snapshot.get("harnesses"))
    routable, _refused = subscription_routable_harnesses(snapshot)
    return {
        harness: {
            "status": str((rows.get(harness) or {}).get("status") or ""),
            "access_profiles_supported": list(
                (rows.get(harness) or {}).get("access_profiles_supported") or []),
            # WHICH seat the engine said an unpinned run would take. The rows are
            # unpinned by design (D28), so this records the evidence, not a pin.
            "subscription_route": routable.get(harness, ""),
        }
        for harness in connected
    }


def _read_harness_snapshot() -> Dict[str, Any]:
    """Use Accounts' projection. A newer read may have overtaken it during sign-in."""
    from ouroboros.gateway.claudexor_accounts import READ_NOT_READ, _status_payload, account_read_revision
    from ouroboros.gateway.models import _subscription_model_catalog

    for attempt in range(2):
        revision = account_read_revision()
        snapshot = _status_payload(True, prefer_newer=True)
        if snapshot["daemon"]["state"] != "running":
            return snapshot
        if attempt or READ_NOT_READ not in (snapshot["reads"].get(k) for k in ("accounts", "catalog")):
            break
    catalog = _subscription_model_catalog()
    return {**snapshot, "account_revision": revision, "model_catalog": catalog["items"],
            "model_sources": catalog["model_sources"], "model_errors": catalog.get("errors", [])}


def _offered_catalog(snapshot: Mapping[str, Any], without: Collection[str]) -> Sequence[Mapping[str, Any]]:
    """Only a source's credentialHarness proves which program its suggestions would use."""
    rows = snapshot.get("model_catalog") or ()
    if not without:
        return rows
    allowed = {source["id"] for source in snapshot.get("model_sources") or ()
               if source.get("credentialHarness") and source["credentialHarness"] not in without}
    return [row for row in rows if row.get("source_id") in allowed]


# The snapshot read runs on its OWN single worker, and one read is shared by
# every completion attempt while it is in flight: a read that outlived its
# bound (issue #464's wedged owned-daemon initialization) is abandoned by the
# awaiting request but not by the executor — a retry JOINS it instead of
# starting another blocked thread. Without this, every timed-out completion
# would consume one worker of the loop's shared default executor for good,
# and once that pool was exhausted every other ``to_thread`` endpoint would
# queue behind the wedge.
_snapshot_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="onboarding-snapshot",
)
_snapshot_inflight: Optional["concurrent.futures.Future[Dict[str, Any]]"] = None
_snapshot_lock = threading.Lock()


def _snapshot_read_future() -> "concurrent.futures.Future[Dict[str, Any]]":
    """The in-flight snapshot read, started if none is running."""
    global _snapshot_inflight
    with _snapshot_lock:
        future = _snapshot_inflight
        if future is None or future.done():
            future = _snapshot_executor.submit(_read_harness_snapshot)
            _snapshot_inflight = future
        return future


async def _engine_snapshot() -> Tuple[Dict[str, Any], Optional[PresetFailure]]:
    """The one shared read a preset stands on, or why there is none."""
    from ouroboros.config import get_onboarding_snapshot_timeout_sec
    from ouroboros.gateway.claudexor_accounts import account_read_revision

    timeout_sec = get_onboarding_snapshot_timeout_sec()
    try:
        snapshot = await asyncio.wait_for(asyncio.wrap_future(_snapshot_read_future()), timeout=timeout_sec)
    except asyncio.TimeoutError:
        # A wedged daemon read (#464) stays on its worker. The wizard can still offer Skip.
        log.warning("Claudexor snapshot for onboarding presets did not answer within %ss", timeout_sec)
        return {}, PresetFailure("daemon_timeout", f"the Claudexor status read did not answer within {timeout_sec}s")
    except Exception as exc:  # a dead/broken engine is a failure, not a crash
        log.warning("Claudexor snapshot for onboarding presets failed", exc_info=True)
        return {}, PresetFailure("daemon_unavailable", f"{type(exc).__name__}: {exc}")
    # The shared read can outlive both the status call and a subsequent account edit.
    if "account_revision" in snapshot and snapshot["account_revision"] != account_read_revision():
        return {}, PresetFailure("daemon_unavailable", "Accounts changed during setup. Try again.")
    return snapshot, None


async def main_signed_out(settings: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[PresetFailure]]:
    """``(read, refusal)`` of a Main that thinks on a plan of this computer's engine: refused where a current read shows
    nobody signed in to it any more, whatever helpers setup goes on without. An engine that does not answer says nothing
    about the account. A key, a local model or another computer's engine is not asked about."""
    from ouroboros.provider_models import parse_model_route

    route = parse_model_route(settings.get("OUROBOROS_MODEL"), use_local=settings.get("USE_LOCAL_MAIN") is True)
    if route.kind != "claudexor" or route.connection or not route.valid:
        return None, None
    snapshot, failure = await _engine_snapshot()
    if failure is not None or _unread(snapshot, catalog=False) is not None:
        return None, None
    source = route.model.partition("=")[0].strip()
    harness = next((str(row.get("credentialHarness") or "") for row in snapshot.get("model_sources") or ()
                    if row.get("id") == source), "") or source
    for wrapper in (snapshot.get("profiles") or {}).get("profiles") or ():
        profile, status = wrapper.get("profile") or {}, wrapper.get("status") or {}
        if (profile.get("harness_id") == harness and profile.get("enabled") and status.get("verification") == "passed"
                and status.get("availability") in (None, "", "available")):
            return snapshot, None
    return None, PresetFailure("main_without_access", f"Main thinks with {harness}, and nobody is signed in to it any more.")


async def resolve_install_preset(
    settings: Optional[Dict[str, Any]] = None,
    *,
    subscriptions_connected: bool = True,
    owner_draft: Optional[ConfiguredSubagents] = None,
    select_model_settings: Optional[Callable[[Mapping[str, Any]], Dict[str, Any]]] = None,
    project_actor_settings: Optional[Callable[[Dict[str, Any]], None]] = None,
    add_reviewers: bool = True,
    left_out: Collection[str] = (),
    recover_edits: bool = False,
    generated_targets: Optional[Mapping[str, set[str]]] = None,
    kept: bool = False,
    seen: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[SubscriptionInstallPreset], Optional[PresetFailure]]:
    """Zero daemon reads for API/local-only, one shared snapshot otherwise (``seen``: the one that vouched for
    Main, ``main_signed_out``). ``add_reviewers=False``
    (``keeps_posted``) picks no reviewer seat; the account and model-list checks stay. ``kept``
    (``install_catalog_kept``): the install's own list stands whatever its programs answer, so they are
    not asked. The engine then only proposes models, and none when it does not answer."""
    snapshot: Dict[str, Any] = {}
    discoveries: Sequence[HarnessDiscovery] = ()
    discovery_counts = {}
    failures: List[OnboardingProgramFailure] = []
    kept = kept and owner_draft is not None
    if subscriptions_connected or generated_targets:
        snapshot, failure = (seen, None) if seen is not None else await _engine_snapshot()
        if failure is None and not kept:
            required_models = set(REVIEWER_PRESET_HARNESSES) if owner_draft is not None else None
            discoveries, failure = verified_harness_discoveries(
                snapshot, required_models_for=required_models, left_out=left_out, targets=generated_targets)
        if failure and not kept:
            if failure.code == "no_verified_account" and not has_startup_ready_provider(settings or {}):
                failure = replace(failure, code="main_without_access")  # the plan that would think is signed out too
            if not failure.programs:
                return None, failure
            failures.extend(failure.programs)
            if generated_targets is not None:  # The omission requests a new proposal, not an edit to the stale list.
                owner_draft, add_reviewers = None, True
        elif owner_draft is None and generated_targets:
            # Replay the proposal with its still-listed models. A newly available
            # higher preference should not replace a model the owner saw. The
            # receipt still counts every model discovered.
            discovery_counts = {d.harness_id: len(d.model_ids) for d in discoveries}
            discoveries = [replace(d, model_ids=tuple(sorted(generated_targets[d.harness_id])))
                           if d.harness_id in generated_targets else d for d in discoveries]

    # Ask the existing compiler which seats a list can fill. Remove each incompatible
    # program once from this same snapshot to name them together. Never return a partial preset.
    omitted = set(left_out).union(p["harness"] for p in failures)
    while True:
        included = [d.harness_id for d in discoveries]
        preset = compile_install_preset(
            discoveries, settings=settings or {}, configured_subagents=owner_draft,
            source=SOURCE_CONFIGURED if owner_draft is not None else SOURCE_ONBOARDING_DEFAULT,
            capability=_harness_capability(snapshot, included) if included else {},
            model_catalog=_offered_catalog(snapshot, omitted),
            select_model_settings=select_model_settings, project_actor_settings=project_actor_settings,
            add_reviewers=add_reviewers,
        )
        refusal = preset.refusal
        if not (refusal and refusal.code == "model_not_in_discovery" and refusal.seat and refusal.seat.harness in included):
            break
        harness = refusal.seat.harness
        failures.append({"harness": harness, "reason": "incompatible", "detail": refusal.message})
        omitted.add(harness)
        discoveries = [d for d in discoveries if d.harness_id != harness]
    draft = {**(settings or {}), **preset.model_settings}
    missing_source = snapshot.get("model_errors") and not has_startup_ready_provider(draft)
    if failures:
        # A surviving helper may have no review seat. Check the actual preview with
        # its proposed Main before offering the omission, using the same snapshot.
        can_keep = preset.ok and not missing_source and bool(included or has_startup_ready_provider(draft))
        if can_keep:
            try:
                if project_actor_settings:
                    project_actor_settings(draft)
                _preview_catalog(preset, draft, recover_edits, omitted)
            except ValueError:
                can_keep = False
        return None, PresetFailure.named(failures, can_exclude=can_keep)
    if not preset.ok:
        return None, PresetFailure(refusal.code, refusal.message) if refusal else PresetFailure(
            "preset_refused", "The preset could not be compiled.")
    if missing_source:
        return None, PresetFailure("daemon_unavailable", "Could not read the subscription models for Main. Try again.")
    if discovery_counts:
        preset = replace(preset, receipt={**preset.receipt, "discovery_counts": discovery_counts})
    return preset, None


# ---------------------------------------------------------------------------
# The install-time latch (server-side authority).
# ---------------------------------------------------------------------------


def install_is_unconfigured(settings: Dict[str, Any]) -> bool:
    """The same configuration check as GET /api/onboarding. A subscription Main counts.
    A returning installation may have removed all access, so this alone cannot prove freshness."""
    return not has_startup_ready_provider(settings)


def _setup_pending(settings: Dict[str, Any]) -> bool:
    """An unrelated save can create the settings file while the first setup is still open."""
    return (not str(settings.get(ONBOARDING_COMPLETED_KEY) or "").strip()
            and not str(settings.get(PRESET_MARKER_KEY) or "").strip()
            and install_is_unconfigured(settings))


def preset_eligible(settings: Dict[str, Any]) -> bool:
    """D-4: no access, completion or preset, and no settings file. The last
    check also protects installations predating both markers."""
    return _setup_pending(settings) and _fresh_settings_file()


def _fresh_settings_file() -> bool:
    """No settings.json at all: a genuinely fresh install (``preset_eligible``)."""
    from ouroboros.config import SETTINGS_PATH

    return not SETTINGS_PATH.exists()


def _write_precondition(expect_preset: bool, read_fingerprint: str, old_settings: Mapping[str, Any],
                        prepare_cards: Optional[Callable[[], None]] = None,
                        reset_claim: Optional[Callable[[], str]] = None):
    """Re-prove eligibility INSIDE the settings lock, against the state this
    write is about to overwrite.

    Use the same settings view as preparation but with ``load_settings_lock_held``:
    the ordinary loader re-reads an undecodable document behind this non-reentrant lock."""
    def _check() -> str:
        from ouroboros.config import load_settings_lock_held
        from ouroboros.settings_integrity import SettingsDocumentUnknown

        # Re-prove the deciding read before recording consent or changing any field.
        if settings_document_digest() != read_fingerprint:
            # Deliberately OVER-refuses in two narrow cases rather than risk
            # under-refusing in any: a write that lands in the microseconds
            # between the digest and the read is rejected even though this
            # request went on to derive from the newer document, and a
            # formatting-only rewrite of identical content is rejected because
            # the comparison is over bytes. Both cost the owner one retry, which
            # then succeeds; the opposite error costs them a change they made.
            return "Settings changed while onboarding was being saved. Reload setup; nothing was written."
        try:
            held = skill_settings(partial(load_settings_lock_held, persist_upgrades=False), strict=True)
        except SettingsDocumentUnknown as exc:
            raise SettingsDocumentUnreadable(str(exc)) from exc
        if held.get(CONNECTIONS_KEY, []) != old_settings.get(CONNECTIONS_KEY, []):
            return "The API connections changed while setup was open. Reload setup; nothing was written."
        if expect_preset and not preset_eligible(held):
            return ("This install is no longer in first-run onboarding; refusing "
                    "to apply install-time agent defaults over it.")
        if reset_claim and (refusal := reset_claim()):
            return refusal  # a headless default claimed this Reset's offer after this request read it
        if prepare_cards:
            prepare_cards()
        return ""

    return _check


# ---------------------------------------------------------------------------
# The endpoint.
# ---------------------------------------------------------------------------


_CLAIMED_CARD = ("Ouroboros already started this Reset's default skills while setup was open, so the skills and the "
                 "connection chosen here cannot be applied and nothing was written. Reload this page to finish setup "
                 "without the Skills step; reloading clears what you entered in setup, including the connection's "
                 "token, so enter it again there. Set up skills and the connection later in Extensions › Skills.")
STARTER_SOURCE_CHANGED = "Nothing was saved. Review the skills whose source changed, then finish setup."
ASSIGNMENTS_FIELD = "assignments_if_unchanged"
ASSIGNMENT_KEYS = (SUBAGENTS_SETTING, *PLACEMENT_KEYS)
ASSIGNMENTS_CODE = "settings_changed_elsewhere"
ASSIGNMENTS_CHANGED = ("Saved agents or their engines changed after setup read them, so nothing was saved. "
                       "Reload saved agents, check them, then start again.")
TIERS_CODE = "tiers_changed_elsewhere"
TIERS_CHANGED = "Speed settings changed during setup. Nothing was saved. Reload this page and start again."
# A preview's own field: the model settings its proposals may fill (absent: any the catalog proposes; ``[]``: none,
# the draft is compiled exactly as sent). The wizard names the slots nobody chose.
PROPOSE_MODELS_FIELD = "propose_models"


def _declared_left_out(body: Mapping[str, Any]) -> Tuple[Tuple[str, ...], str]:
    """The same optional list on Preview and Start. A malformed choice must never silently include a program."""
    names = body.get(LEFT_OUT_FIELD, [])
    if not (isinstance(names, list) and all(name in PRESET_HARNESSES for name in names) and len(set(names)) == len(names)):
        return (), f"{LEFT_OUT_FIELD} must list distinct program ids from {', '.join(PRESET_HARNESSES)}."
    return tuple(names), ""


def _assignment_tokens(body: Mapping[str, Any], document: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    """Issue a guard only on a fresh read. A posted roster keeps the guard from its original preview."""
    if SUBAGENTS_SETTING in body:
        return None
    from ouroboros.gateway.owner_settings import setting_tokens

    return setting_tokens(dict(document), ASSIGNMENT_KEYS)


def _assignments_refusal(
    body: Mapping[str, Any], document: Optional[Mapping[str, Any]] = None,
) -> Optional[JSONResponse]:
    """Check the draft's guard before judging its placements. Preview supplies its one read; Start takes a strict
    read here and repeats the comparison under the write lock. An unreadable document has its own refusal."""
    if {AGENT_FAST, AGENT_REVISIONS, "fast_bind_id", "agent_fast", "agent_processing", "role_fast"} & body.keys():
        return unsaved_error("Choose processing tiers in Settings.", 400)
    if ASSIGNMENTS_FIELD not in body:
        return None
    sent = body[ASSIGNMENTS_FIELD]
    if not (isinstance(sent, dict) and set(sent) == set(ASSIGNMENT_KEYS)
            and all(isinstance(value, str) for value in sent.values())):
        return unsaved_error(f"{ASSIGNMENTS_FIELD} must be the object the setup preview answered; nothing was saved.", 400)
    from ouroboros.gateway.owner_settings import check_setting_tokens

    settings = None
    try:
        if document is None:
            settings, document = _setup_read()
        check_setting_tokens(dict(document), dict(sent))
    except SettingsDocumentUnreadable as exc:
        return unsaved_error(str(exc), 409, code="settings_unreadable")
    except SettingsChangedElsewhere:
        # A tier change can also move the automatic roster. Only a page reload refreshes both reads.
        if settings is not None and (refusal := _tiers_refusal(body, settings, document)) is not None:
            return refusal
        return unsaved_error(ASSIGNMENTS_CHANGED, 409, code=ASSIGNMENTS_CODE)
    return None


def _as_written(settings: Mapping[str, Any], stored: Mapping[str, Any]) -> Dict[str, Any]:
    """``settings`` as the one write places it: a PR-era engine saved in the stored roster moves beside it by stable
    id (``carry_legacy_computers``), so a roster is judged on the places it will keep, not on the engine-less copy a
    draft sends."""
    from ouroboros.remote_placement import carry_legacy_computers, stored_first

    placed = stored_first(settings, stored)  # saved provenance wins by id; a draft's own engine never overrides it
    carry_legacy_computers(placed, stored, keep_clear=True)
    return placed


_MAIN_KEY, _LIGHT_KEY, _SAFETY_KEY = "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY"
_FALLBACKS_KEY = "OUROBOROS_MODEL_FALLBACKS"
# What an empty Main asks the first-run catalog for, beside Main itself, when Start receives it empty.
_FIRST_RUN_KEYS = (_MAIN_KEY, _LIGHT_KEY, "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS")
_SETUP_ROLE_KEYS = (*_FIRST_RUN_KEYS, _FALLBACKS_KEY, _SAFETY_KEY)  # the slots the setup body writes


def _declared_proposals(body: Mapping[str, Any]) -> Tuple[Optional[set], str]:
    """``(the model settings the body names as still the wizard's own proposal, error)``: ``propose_models``, ``None``
    when the body names none, and the refusal a malformed declaration answers."""
    if PROPOSE_MODELS_FIELD not in body:
        return None, ""
    listed = body[PROPOSE_MODELS_FIELD]
    if not (isinstance(listed, list) and all(isinstance(key, str) for key in listed)):
        return None, f"{PROPOSE_MODELS_FIELD} must be a list of model settings."
    return set(listed), ""


def _left_to_access(declared: Optional[set], authored: set, settings: Mapping[str, Any]) -> set:
    """The Light and Fallbacks Start leaves unsaved, as a Settings save leaves an untouched proposal: declared still
    the wizard's own, set by no saved document or operator variable (``authored``) and what the next read proposes
    for the access this write saves, so they keep following it (a local Fallback box ticked or cleared later moves
    the chain). Any other value is saved as sent, blank included."""
    if not declared:
        return set()
    proposals = apply_runtime_provider_defaults({**settings, **provider_slot_proposals(dict(settings))})[0]
    return {key for key in (_LIGHT_KEY, _FALLBACKS_KEY) if key in declared and key not in authored
            and str(settings.get(key) or "") == str(proposals.get(key) or "")}


def _role_keys() -> Tuple[str, ...]:
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS

    return tuple(MODEL_ROLE_SETTINGS.values())


def _start_leaves_open(body: Mapping[str, Any], authored: set[str]) -> set[str]:
    """An omitted role keeps its saved or operator choice, else it is open to proposals. With an empty Main the
    first-run catalog may also fill empty Light, Vision and Consciousness. Other posted values are explicit."""
    first_run = not body.get(_MAIN_KEY)
    return {key for key in _role_keys() if key not in authored and (
        key not in body or (first_run and key in _FIRST_RUN_KEYS and not body[key]))}


def _same_subscription(light: Any, main: Any) -> bool:
    """Whether ``light`` runs on the very engine and subscription source as ``main`` (so it costs no key)."""
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model

    try:
        return (parse_claudexor_model(str(light))[0] == parse_claudexor_model(str(main))[0]
                and claudexor_engine(str(light), use_local=False) == claudexor_engine(str(main), use_local=False))
    except ValueError:
        return False


def _offered_models(found: Mapping[str, Any], current: Mapping[str, Any], open_keys: set[str]) -> Dict[str, Any]:
    """The ONE map of model proposals the preview offers and Start fills, limited to ``open_keys``: the catalog's,
    then ``subscription_slot_defaults`` on the Main this body keeps, so a subscription Main recruits no paid Light or
    Fallback. A Light on that Main's own engine and source (the catalog's, offered or still held) stays, as the
    wizard keeps it (``followSubscriptionDefaults``)."""
    proposals = {key: value for key, value in found.items() if key in open_keys}
    main = proposals.get(_MAIN_KEY, current.get(_MAIN_KEY))
    defaults = subscription_slot_defaults({**current, _MAIN_KEY: main})
    if _same_subscription(proposals.get(_LIGHT_KEY, current.get(_LIGHT_KEY)), main):
        defaults.pop(_LIGHT_KEY, None)
    proposals.update({key: value for key, value in defaults.items() if key in open_keys})
    return proposals


def _held_roles(body: Mapping[str, Any], settings: Mapping[str, Any],
                stored: Mapping[str, Any]) -> Tuple[Dict[str, Any], set[str]]:
    """The model roles this install authors, and which of them an operator's variable sets (never our echo; Safety is
    disk-authored). A saved value is authored, blank included, but a blank Main names none. A role saved for this
    computer's model is not that id on the network: where the body no longer routes it here, it is unchosen again."""
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS
    from ouroboros.route_choice import box_checked

    operator = operator_variables(skill_environ(), set(_role_keys()) - stored.keys() - {_SAFETY_KEY})
    held = {**operator, **{key: stored[key] for key in _role_keys() if key in stored and (stored[key] or key != _MAIN_KEY)}}
    for role, local in zip(("main", "light", "consciousness", "fallback"), draft_local_model(body, settings)[1]):
        if not local and box_checked(settings.get(f"USE_LOCAL_{role.upper()}")):
            held.pop(MODEL_ROLE_SETTINGS[role], None)
    return held, held.keys() & operator.keys()


def _adds_nothing(key: str, value: Any, body: Mapping[str, Any], read: Mapping[str, Any]) -> bool:
    """A field the body does not name whose value is the one in force already: saving it would only turn an inherited
    default, a launch variable or a saved zero into a choice nobody made."""
    from ouroboros.route_choice import box_checked

    held = read.get(key)
    return key not in body and (box_checked(value) == box_checked(held) if isinstance(value, bool)
                                else str(value or "") == str(held or ""))


def _left_by_main(body: Mapping[str, Any], main: Any, read: Mapping[str, Any]) -> Dict[str, Any]:
    """The role maps without what a Main sent without them leaves behind: the size of context chosen for the model it
    was, and its account unless the subscription is the same (the rule of ``owner_effort._write_main_route``)."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, normalize_model_role_options

    held, left = read.get(_MAIN_KEY), {}
    if _MAIN_KEY in body and str(main) != str(held):
        for key in (MODEL_CONTEXT_WINDOWS_KEY, *(() if _same_subscription(main, held) else (MODEL_ACCOUNTS_KEY,))):
            options = normalize_model_role_options(key, read.get(key))[0]
            if key not in body and options.pop("main", None):
                left[key] = normalize_model_role_options(key, options)[1]
    return left


def _local_fallback_kept(prepared: Dict[str, Any], body: Mapping[str, Any], read: Mapping[str, Any],
                         stored: Mapping[str, Any]) -> Dict[str, Any]:
    """The local runtime chosen alone as the fallback (``server_runtime.local_fallback_only``) through Preview and Start.
    A chain ``body`` still sends is the owner's, whatever its text: saved as sent, and the choice ends. With none sent
    (``_prepared_settings`` leaves out the one named untouched) the Settings save's one rule keeps it
    (``gateway.settings._local_fallback_choice``): the saved blank stays, and the choice beside it while the body keeps
    the Fallback box. ``prepared`` takes the chain in force; the result is what the write saves beside it. Only Settings
    › Models makes the choice, so a body's own copy of it is never read."""
    from ouroboros.gateway.settings import _local_fallback_choice

    if _FALLBACKS_KEY in body:
        prepared.pop(LOCAL_FALLBACK_ONLY_KEY, None)
        return {}
    return _local_fallback_choice(prepared, dict(stored), {}, dict(read), ())


def _prepared_settings(body: Dict[str, Any], read: Mapping[str, Any], stored: Mapping[str, Any],
                       ) -> Tuple[Dict[str, Any], Dict[str, Any], set[str], Dict[str, Any], str]:
    """(old_settings, prepared_settings, authored model roles, the setup's disk choices, error) from the one
    strict ``_setup_read``. A role the body leaves out, or leaves empty for a pending subscription to propose, keeps
    what the install authors (``_held_roles``); an unauthored Light or Fallbacks left out takes
    ``subscription_slot_defaults``; the local-only Fallback choice is kept as Settings keeps it (``_local_fallback_kept``).
    A new install saves the whole draft. Over a saved document only what the body names and what follows from it is
    saved (``_adds_nothing``), so a second setup without an edit changes nothing."""
    # Like bootstrap and the starter list, ``read`` is the current document with operator env, not our old mirrors.
    # It wrote nothing; only completion persists the compatibility upgrades first (``migrate=True``).
    old_settings = dict(read)
    if CONNECTIONS_KEY in body and CONNECTIONS_READ_FIELD in body:
        # A full list can echo a blank from another window. Bind the read before restoring keys;
        # _write_precondition already protects this deciding read through the write.
        from ouroboros.gateway.owner_settings import check_setting_tokens

        token = body[CONNECTIONS_READ_FIELD]
        if not isinstance(token, str):
            return old_settings, {}, set(), {}, f"{CONNECTIONS_READ_FIELD} must be the setup read token."
        try:
            check_setting_tokens(dict(stored), {CONNECTIONS_KEY: token}, effective=old_settings)
        except SettingsChangedElsewhere as exc:
            raise LaunchRowsChanged("API connections changed. Reload setup before saving your changes.") from exc
    # The read shows the local-only choice as Main's local label, never a chain. A body that names Fallbacks untouched
    # (``propose_models``, ``initialState.localFallbackOnly``) or leaves it out authors none: the label is judged and
    # saved as the blank it reads, which stays the install's own with the box ticked or cleared.
    untouched = local_fallback_only(stored, old_settings) and (
        _FALLBACKS_KEY not in body or _FALLBACKS_KEY in (_declared_proposals(body)[0] or ()))
    if untouched:
        body = {key: value for key, value in body.items() if key != _FALLBACKS_KEY}
    draft, saved = _as_written(body, old_settings), _as_written(agent_catalog_view(old_settings), old_settings)
    error = roster_save_error(draft.get(SUBAGENTS_SETTING), saved, draft)  # twins: only a roster change is judged
    connected, skipped = parse_subscription_intent(body)
    pending = connected and not skipped
    held, operator = _held_roles(body, old_settings, stored)
    if untouched:
        held[_FALLBACKS_KEY] = stored[_FALLBACKS_KEY]
    # Beside a chosen Main an empty field is the owner's own ("uses Main", no chain); beside an empty one it asks.
    left = _start_leaves_open(body, set())
    kept = {key: held[key] for key in _SETUP_ROLE_KEYS if key in left and key in held and (pending or key not in body)}
    # Main, and a choice about to be saved from the operator's environment, pass the same route checks as a posted one.
    # A role left out of a new install's draft is empty, and so is one whose model only this computer ran and no longer does.
    empty = {key: "" for key in _SETUP_ROLE_KEYS if not stored or key in stored and key not in held or (
        untouched and key == _FALLBACKS_KEY)}
    posted = {**empty, **body, "LOCAL_ROUTING_MODE": draft_routing_mode(body),
              **{key: value for key, value in kept.items() if key in operator or key == _MAIN_KEY}}
    posted_rows = []
    fields, error = ({}, error) if error else validate_setup_choices(posted, old_settings, posted_out=posted_rows)
    if error:
        return old_settings, {}, set(), {}, str(error)
    fields.update(kept)
    prepared = {**old_settings, **fields}
    defaults = {key: value for key, value in subscription_slot_defaults(prepared).items()
                if key not in body and key not in held}
    defaults.update(_left_by_main(body, prepared.get(_MAIN_KEY), old_settings))
    fields.update(defaults)
    prepared.update(defaults)
    disk = {}
    if CONNECTIONS_KEY in fields:
        # Compare the authored rows with every echo still masked, before restoration.
        shown, wanted = read.get(CONNECTIONS_KEY, []), fields.pop(CONNECTIONS_KEY)
        if wanted != shown or typed_connection_secret_fields(posted_rows):
            disk = authored_list(CONNECTIONS_KEY, dict(stored), shown, wanted, posted=posted_rows)
            landed = {key: value for key, value in {**stored, **disk}.items() if value is not None}
            prepared[CONNECTIONS_KEY] = settings_in_place_of(landed)[CONNECTIONS_KEY]
    normalized, _changed, _keys = apply_runtime_provider_defaults(prepared)
    kept_fallback = _local_fallback_kept(normalized, body, old_settings, stored)
    if LOCAL_FALLBACK_ONLY_KEY in stored and LOCAL_FALLBACK_ONLY_KEY not in kept_fallback:
        kept_fallback[LOCAL_FALLBACK_ONLY_KEY] = None
    fields = {key: normalized[key] for key in fields if (key != _SAFETY_KEY or normalized[key] or key in stored)
              and not (stored and _adds_nothing(key, normalized[key], body, old_settings))}
    try:  # the wizard's starter and hub-trust choices join the same one write
        skills = onboarding_skill_choices(body, normalized)
    except ValueError as exc:
        return old_settings, {}, set(), {}, str(exc)
    normalized.update(skills)
    if not has_startup_ready_provider(normalized) and not pending:
        return old_settings, {}, set(), {}, (
            "Connect a model-capable subscription, an API key, or a local model before finishing."
        )
    return old_settings, normalized, set(held), {**fields, **disk, **kept_fallback, **skills}, ""


def _tiers_chosen(body: Mapping[str, Any], current: Mapping[str, Any], read: Mapping[str, Any]) -> bool:
    """A draft that binds its tier read (``TIERS_READ_FIELD``) chooses the role tier map by posting it, even one equal
    to that read; for an older client only a map other than the one read is a choice."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, normalize_model_role_options

    if TIERS_READ_FIELD in body:
        return tiers in body
    return normalize_model_role_options(tiers, current.get(tiers))[1] != normalize_model_role_options(tiers, read.get(tiers))[1]


def _tiers_refusal(body: Mapping[str, Any], settings: Mapping[str, Any], stored: Mapping[str, Any],
                   *, fast: Optional[dict] = None) -> Optional[JSONResponse]:
    if TIERS_READ_FIELD in body and body[TIERS_READ_FIELD] != setup_tier_read_token(settings, stored, fast=fast):
        return unsaved_error(TIERS_CHANGED, 409, code=TIERS_CODE)
    return None


def _setup_read() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read effective settings and their source together. The roster, engines, guard and draft
    must agree even if the file changes afterwards. Only absence admits defaults. An unreadable
    file raises ``SettingsDocumentUnreadable`` (409 settings_unreadable)."""
    from ouroboros.gateway.owner_settings import settings_read_view
    from ouroboros.settings_integrity import settings_read_environ

    with settings_read_environ(skill_environ()):
        return settings_read_view(strict=True)


def install_catalog_kept(document: Mapping[str, Any]) -> bool:
    """Whether this install's catalog is its own (saved, Off and empty included, or an operator's variable), not the
    read's automatic one: the wizard shows and saves it as it is, never gaining the preset's reviewers (#2969).
    ``document`` is the read the caller shows and guards (``_setup_read``)."""
    from ouroboros.server_runtime import automatic_catalog

    return not automatic_catalog(document)


def _configured_owner_draft(
    body: Mapping[str, Any], *, saved: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[ConfiguredSubagents], str]:
    """Parse the posted catalog or show the saved or operator roster from this one read.
    Only an automatic roster gets generated. Keep payment evidence out of the draft."""
    if SUBAGENTS_SETTING not in body:
        from ouroboros.server_runtime import settings_read_catalog

        if saved is None:
            return None, ""
        body = {SUBAGENTS_SETTING: settings_read_catalog(dict(agent_catalog_view(saved)))}
        if body[SUBAGENTS_SETTING] is None:
            return None, ""
    try:
        return normalize_configured_subagents(body.get(SUBAGENTS_SETTING))[0], ""
    except ValueError as exc:
        return None, str(exc)


def with_factory_review_rows(catalog: Mapping[str, Any], doc: Mapping[str, Any], *, recovery: bool = False) -> Dict[str, Any]:
    """A generated catalog nobody marked gains the factory reviewer rows (the never-configured
    read's own minting), so the wizard shows the reviewers the install will run."""
    from ouroboros.configured_subagents import MAX_CONFIGURED_SUBAGENTS
    from ouroboros.subscription_install_presets import factory_review_rows

    items = list(catalog.get("items") or [])
    if any(item.get("review_eligible") and item.get("enabled", True) for item in items):
        return dict(catalog)
    source = {**doc, SUBAGENTS_SETTING: json.dumps(catalog)}
    if recovery:
        minted = factory_review_rows(source, recovery=True)
        if len(items) + len(minted) > MAX_CONFIGURED_SUBAGENTS:
            raise ValueError(f"Adding the replacement reviewers would exceed the {MAX_CONFIGURED_SUBAGENTS}-agent limit. "
                             f"Mark an available agent as Reviewer or reduce the list to {MAX_CONFIGURED_SUBAGENTS - len(minted)}.")
        return {**catalog, "items": items + minted}
    taken = {item.get("subagent_id") for item in items}
    minted = [row for row in factory_review_rows(source) if row.get("subagent_id") not in taken]
    return {**catalog, "items": (items + minted)[:MAX_CONFIGURED_SUBAGENTS]}


def keeps_posted(owner_draft: Optional[ConfiguredSubagents], *, allow_empty: bool, kept: bool) -> bool:
    """Decide before picking seats. Only a missing draft or a legacy unmarked, nonempty draft on an automatic
    catalog needs reviewer proposals. A disabled mark still counts as a choice; the save judge checks consent."""
    if owner_draft is None:
        return False
    return allow_empty or kept or not owner_draft.items or any(row.review_eligible for row in owner_draft.items)


def preset_saving(preset: SubscriptionInstallPreset, catalog: Mapping[str, Any]) -> SubscriptionInstallPreset:
    """The preset writing ``catalog``; its receipt describes the bytes it saves."""
    config = normalize_configured_subagents(catalog)[0]
    shown = configured_subagents_dict(config)
    receipt = {**preset.receipt, "available_subagents": shown,
               "available_subagents_fingerprint": configured_subagents_fingerprint(config),
               "review_pool": [row["subagent_id"] for row in shown["items"] if row.get("review_eligible") is True]}
    return replace(preset, available_subagents=serialize_configured_subagents(config), receipt=receipt)


def recovery_reviewers(catalog: Mapping[str, Any], doc: Mapping[str, Any],
                       programs: Optional[Collection[str]] = None) -> Dict[str, Any]:
    """Unmark enabled reviewers from the omitted programs. Full Skip
    also unmarks enabled reviewers without configured model access.
    Only losing an active reviewer can trigger replacements in this first draft."""
    from ouroboros.configured_subagents import validate_unique_engines
    from ouroboros.provider_models import model_has_credentials_in_settings

    def affected(route):
        if route["kind"] == "agent_session":
            return programs is None or route["target_id"].partition("=")[0] in programs
        return programs is None and not model_has_credentials_in_settings(route["target_id"], doc)

    rows = catalog["items"]
    removed = {row["subagent_id"] for row in rows if row.get("review_eligible") and row.get("enabled", True)
               and affected(row["route"])}
    if not removed:
        return dict(catalog)
    # Two identical reviewer seats are legal but two unmarked copies may not be.
    # Ask for the edit instead of losing one seat's id, switch or description.
    result = {**catalog, "items": [{key: value for key, value in row.items() if key != "review_eligible"}
                                   if row["subagent_id"] in removed else row for row in rows]}
    validate_unique_engines(normalize_configured_subagents(result)[0], doc)
    return with_factory_review_rows(result, doc, recovery=True)


def _preview_catalog(preset: SubscriptionInstallPreset, settings: Mapping[str, Any], recover_edits: bool,
                     left_out: Collection[str], skip: bool = False) -> Dict[str, Any]:
    catalog = json.loads(preset.available_subagents)
    if preset.source == SOURCE_ONBOARDING_DEFAULT:
        return with_factory_review_rows(catalog, settings, recovery=bool(skip or left_out))
    if recover_edits and (skip or left_out):
        return recovery_reviewers(catalog, settings, None if skip else left_out)
    return catalog


async def api_onboarding_model_catalog(request: Request) -> JSONResponse:
    """List models for draft access (keys, connections and local model) while Main is still unchosen."""
    from ouroboros.gateway.models import draft_catalog
    from ouroboros.gateway.onboarding_host import read_onboarding_draft
    from ouroboros.settings_setup_contract import draft_access

    body = await read_onboarding_draft(request)
    if isinstance(body, JSONResponse):
        return body
    provider_id = request.query_params.get("provider_id")
    if provider_id is not None and not provider_id.strip():
        return unsaved_error("provider_id must name one connection.", 400)
    saved = skill_settings()
    connections, keys, typed, error = draft_access(body, saved)
    if error:
        return unsaved_error(error, 400, code="invalid_onboarding_settings")
    local = {key: body[key] for key in ("LOCAL_MODEL_SOURCE", "LOCAL_MODEL_FILENAME", "LOCAL_MODEL_CONTEXT_LENGTH") if key in body}
    return JSONResponse(await draft_catalog(saved, {**saved, **keys, CONNECTIONS_KEY: connections, **local}, typed,
                                             provider_id=provider_id))


async def api_onboarding_subagents_preview(request: Request) -> JSONResponse:
    """Read-only canonical preview for the wizard; never persists or projects env."""
    from ouroboros.gateway.onboarding_host import read_onboarding_draft

    body = await read_onboarding_draft(request)
    if isinstance(body, JSONResponse):
        return body

    try:  # ONE read: the guard, the install's own catalog, where each agent runs and the settings a draft is judged on
        saved_settings, stored = _setup_read()
    except SettingsDocumentUnreadable as exc:
        return unsaved_error(str(exc), 409, code="settings_unreadable")
    if (refusal := _assignments_refusal(body, stored)) is not None:
        return refusal
    read = _assignment_tokens(body, stored)  # a change after this read refuses Start, never rides in unseen
    kept = install_catalog_kept(stored)
    owner_draft, draft_error = _configured_owner_draft(body, saved=saved_settings if kept else None)
    if draft_error:
        return unsaved_error(
            draft_error, 400, code="invalid_available_subagents",
            diagnostics=[{"code": "invalid_available_subagents", "message": draft_error}],
        )
    try:
        _old_settings, current, authored, _beside, error = _prepared_settings(body, saved_settings, stored)
    except LaunchRowsChanged as exc:
        return unsaved_error(str(exc), 409, code="launch_rows_changed")
    if error:
        return unsaved_error(
            error, 400, code="invalid_onboarding_settings",
            diagnostics=[{"code": "invalid_onboarding_settings", "message": error}],
        )
    subscriptions_connected, skip_presets = parse_subscription_intent(body)
    fill, fill_error = _declared_proposals(body)
    left_out, left_error = _declared_left_out(body)
    if fill_error or left_error:
        return unsaved_error(fill_error or left_error, 400, code="invalid_onboarding_settings")
    # The wizard names the slots still its proposal's. A body without the field may be offered any model the catalog
    # proposes (none over a model of its own); the rest it takes as Start fills it, so a Light or Fallback it sends stays.
    project_tiers = partial(read_retained_tiers, document=stored, chosen=_tiers_chosen(body, current, saved_settings))
    from ouroboros.gateway.settings import ALLOW_EMPTY_REVIEW_POOL
    as_posted = keeps_posted(owner_draft, allow_empty=body.get(ALLOW_EMPTY_REVIEW_POOL) is True, kept=kept)
    recover_edits = owner_draft is not None and not kept and _setup_pending(saved_settings)
    seen, failure = await main_signed_out(current)
    if failure is not None:
        return failure.as_response(preview=True, recovering=bool(skip_presets or left_out))
    preset, failure = await resolve_install_preset(
        current,
        subscriptions_connected=subscriptions_connected and not skip_presets,
        owner_draft=owner_draft,
        select_model_settings=lambda found: _offered_models(found, current, (
            fill if fill is not None else _start_leaves_open(body, authored) | found.keys()) - authored),
        project_actor_settings=project_tiers,
        add_reviewers=not as_posted, left_out=left_out, recover_edits=recover_edits, kept=kept, seen=seen,
    )
    if failure is not None:
        return failure.as_response(preview=True, recovering=bool(skip_presets or left_out))
    assert preset is not None
    current.update(preset.model_settings)  # the one draft its roster, reviewers and limits are made for
    project_tiers(current)  # with the tiers Start reads for it
    try:
        catalog = _preview_catalog(preset, current, recover_edits, left_out, skip_presets)
        available = normalize_configured_subagents(catalog)[0]
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="invalid_onboarding_settings")
    from ouroboros.pricing import spend_coverage
    from ouroboros.remote_placement import new_sessions_computer, stored_places, writer_computers

    shown = configured_subagents_dict(available)
    # Pricing a draft: no live Fast proof is borrowed for a roster that has not been saved.
    gaps, partly_counted = spend_coverage(current, shown)
    # Where each agent runs is what the save keeps beside the roster for its stable id (a PR-era engine saved in the
    # roster included) in the read the guard vouches for, never what this draft's copy of the row says: an edited or
    # reposted row keeps its place.
    assigned = writer_computers(serialize_configured_subagents(available), current, stored)
    places = stored_places(stored)
    drafted = {row.subagent_id: row.route.engine for row in (owner_draft.items if owner_draft is not None else ())
               if row.route.is_session and row.route.engine}  # a supplied row: its own copy, never saved from here
    agents = {}
    for row in shown["items"]:
        ident, route = row["subagent_id"], row["route"]
        for key in ("engine", "workspace", "pin_engine"):
            route.pop(key, None)
        if ident in assigned:
            agents[ident] = assigned[ident]
        if ident in places:  # a row on disk: the saved provenance wins, its engine only beside the pin saved with it
            engine, pin = places[ident]
            engine = engine if pin and route.get("credential_profile_id") == pin else ""
        else:  # a row not on disk is shown as it was supplied
            engine = drafted.get(ident, "")
        if route["kind"] == "agent_session" and engine:
            route["engine"] = engine  # preview only: the saved account's original computer
    return JSONResponse({
        "ok": True,
        "model_settings": preset.model_settings,
        "available_subagents": shown,
        "computers": {"new_sessions": new_sessions_computer(current), "agents": agents},
        "processing_preference": "",
        **({ASSIGNMENTS_FIELD: read} if read else {}),
        # What the limits of this draft cannot count, as Dashboard › Costs names it after the save.
        "known_spend_gaps": gaps, "partly_counted_spend": partly_counted,
        "source": preset.source,
        "diagnostics": list(preset.diagnostics),
    })


def _persist(request: Request, old_settings: Dict[str, Any], choices: DecidedSettings,
             install_preset_applied: bool,
             boundary: CommitBoundary, read_fingerprint: str, condition: Optional[Dict[str, str]] = None,
             *, consent: Any = None, explicit_choice: bool = False, recovery: Any = None) -> dict:
    """The ONE write, plus the established post-save seams.

    ``boundary`` is committed the instant the bytes land, so the endpoint can
    distinguish "the transaction was refused" from "the transaction landed and
    a later step failed". Return the installed view for the remaining setup effects, never
    project the pre-write draft (which may answer differently on inherited rows and roles)."""
    from ouroboros.config import apply_settings_to_env, get_runtime_mode
    from ouroboros.gateway.settings import (
        _apply_settings_save_side_effects,
        _start_supervisor_if_needed_for_request,
    )

    def carded(commit) -> bool:
        consent.record()
        commit()
        return True

    # Consent and disk publication are ordered with ordinary Settings writes. A failed Start leaves the consent unsaved.
    with settings_document_mutation():
        # While an unfinished Update may stop this Start to ask, its cards are recorded once every check has passed.
        late = bool(consent and recovery and recovery.may_stop())
        try:
            _owner_write_settings(
                choices,
                allow_safety_lowering=True,  # the owner's own setup: the models it saves move the Safety checker
                precondition=_write_precondition(
                    install_preset_applied, read_fingerprint, old_settings, consent.record if consent and not late else None,
                    lambda: reset_claim_refusal(request_drive_root(request),
                                                str(choices.get(RESET_SELECTION_SETTING) or ""), old_settings,
                                                explicit=explicit_choice),
                ),
                boundary=boundary,
                if_unchanged=condition,
                recovery=recovery,
                **({"commit_if_current": carded} if late else {}),
            )
        finally:
            if consent and not boundary.committed:
                consent.unsaved()
        # STILL under the lock, symmetric with the generic save's locked body:
        # released after the write alone, a concurrent writer could persist AND
        # project a newer document before this transaction projects its
        # pre-prepared snapshot — stamping stale values back over the
        # environment the newer write just projected.
        # The RUNNING process keeps its boot runtime mode; the owner's next-boot
        # choice lives on disk only (identical to the endpoint this replaces).
        if consent and consent.selection:  # a Reset draft is activated by the receipt this write committed
            boundary.at("connection card consent")
            consent.saved()
        boundary.at("environment projection")
        current = apply_runtime_provider_defaults(skill_settings(strict=True))[0]
        apply_settings_to_env({**current, "OUROBOROS_RUNTIME_MODE": get_runtime_mode()})
        boundary.at("supervisor start")
        _start_supervisor_if_needed_for_request(request, current)
        boundary.at("hot-reload")
        changed = [
            key for key in current
            if str(current.get(key, "") or "") != str(old_settings.get(key, "") or "")
        ]
        _apply_settings_save_side_effects(request, current, old_settings, changed)
        return current


async def api_onboarding_complete(request: Request) -> JSONResponse:
    """POST /api/onboarding/complete — finish onboarding in ONE transaction."""
    from ouroboros.config import get_runtime_mode, normalize_runtime_mode
    from ouroboros.gateway.onboarding_host import read_onboarding_draft
    from ouroboros.settings_tier_boot import RECOVERY_FIELD, RecoveryRequest
    from supervisor.state_initialization import first_state_pending as first_state_due

    body = await read_onboarding_draft(request)
    if isinstance(body, JSONResponse):
        return body
    recovery = RecoveryRequest("onboarding", body)  # this Start exactly, and its answer while an Update is unfinished
    body.pop(RECOVERY_FIELD, None)
    attempt_id, attempt_error = parse_completion_attempt(body)
    declared, declared_error = _declared_proposals(body)
    left_out, left_error = _declared_left_out(body)
    if attempt_error or declared_error or left_error:
        return unsaved_error(attempt_error or declared_error or left_error, 400)
    from ouroboros.gateway.settings import ALLOW_EMPTY_REVIEW_POOL, REVIEW_LANES_KEY, review_pool_save_judgement, _run_settings_writer

    allow_empty_pool = body.get(ALLOW_EMPTY_REVIEW_POOL) is True
    if (refusal := _assignments_refusal(body)) is not None:
        return refusal
    condition = dict(body.get(ASSIGNMENTS_FIELD, {}))
    owner_draft, draft_error = _configured_owner_draft(body)
    if draft_error:
        return unsaved_error(draft_error, 400, code="invalid_available_subagents")

    subscriptions_connected, skip_presets = parse_subscription_intent(body)
    # Reject a skipped session before even the migration write.
    refresh = f"Run Preview without {SUBAGENTS_SETTING} and send the displayed list to Start."
    targets: Optional[Dict[str, set[str]]] = None
    if body.get(GENERATED_SUBAGENTS_FIELD) is True and owner_draft is not None and owner_draft.items:
        targets = {}
        for row in owner_draft.items:
            if not row.route.is_session:
                continue
            harness, _, model = row.route.target_id.partition("=")
            if skip_presets or harness in left_out:
                return unsaved_error(f"The generated list still includes {harness}. {refresh}",
                                     400, code="invalid_onboarding_settings")
            if row.enabled:
                targets.setdefault(harness, set()).add(model)

    # Complete startup migrations before capturing freshness; our own migration is not a concurrent edit. A Start that
    # can still end in a question saves nothing first: its read migrates in memory and the write it is allowed lands that.
    from ouroboros.config import load_settings
    if not recovery.may_stop():
        migration = await _run_settings_writer(lambda *_: load_settings(migrate=True), request, None)
        if isinstance(migration, JSONResponse):
            return migration
    # The fingerprint still precedes the deciding read: concurrent owner changes must refuse the save.
    read_fingerprint = settings_document_digest()
    try:  # strict: a read that fails never becomes the defaults this save would write over the saved document
        saved_settings, stored = _setup_read()
    except SettingsDocumentUnreadable as exc:
        return unsaved_error(str(exc), 409, code="settings_unreadable")
    try:
        old_settings, current, authored, disk, error = _prepared_settings(body, saved_settings, stored)
    except LaunchRowsChanged as exc:
        return unsaved_error(str(exc), 409, code="launch_rows_changed")
    if error:
        return unsaved_error(error, 400)
    from ouroboros.gateway.owner_settings import setting_tokens
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY

    if TIERS_READ_FIELD in body:
        # Setup can change who pays or reset Main to Default. Only Settings can confirm Fast.
        # Bind the very choices we checked through the locked write, even for identical map bytes.
        from ouroboros.provider_connections import recorded_role_fast, settings_snapshot

        fast = recorded_role_fast(settings_snapshot())
        if (refusal := _tiers_refusal(body, saved_settings, stored, fast=fast)) is not None:
            return refusal
        condition.update(setting_tokens(stored, [MODEL_PROCESSING_PREFERENCES_KEY], effective=saved_settings, fast=fast))

    tiers_chosen = _tiers_chosen(body, current, old_settings)
    recovery.setup_chose_tiers = tiers_chosen and TIERS_READ_FIELD in body
    project_tiers = partial(read_retained_tiers, document=stored, chosen=tiers_chosen)
    eligible = preset_eligible(old_settings)
    kept = install_catalog_kept(stored)
    seen: Optional[Dict[str, Any]] = None
    if eligible or current.get("OUROBOROS_MODEL") != old_settings.get("OUROBOROS_MODEL"):  # a Main this Start chooses
        seen, failure = await main_signed_out(current)
        if failure is not None:
            return failure.as_response()
    apply_defaults = eligible and not skip_presets
    if apply_defaults and left_out and kept and owner_draft is None:
        owner_draft, error = _configured_owner_draft(body, saved=saved_settings)
        if error:
            return unsaved_error(error, 400, code="invalid_available_subagents")

    # Replay automatic recovery with Preview's compiler. A language save can close
    # install-time generation, so a selective omission then needs the displayed list.
    replay = targets is not None and not kept and bool(skip_presets or left_out)
    if left_out and not skip_presets and not kept and not eligible and owner_draft is None:
        return unsaved_error(f"Setup needs the displayed list. {refresh}", 400, code="invalid_onboarding_settings")
    if replay and bool(targets) != (subscriptions_connected and not skip_presets):
        return unsaved_error(f"The list does not match the chosen programs. {refresh}", 400, code="invalid_onboarding_settings")
    recover = skip_presets and owner_draft is None and not kept and _setup_pending(old_settings)
    if recover and ASSIGNMENTS_FIELD not in body:
        condition.update(_assignment_tokens(body, stored) or {})  # guard the automatic roster alongside any tiers
    preset: Optional[SubscriptionInstallPreset] = None
    preset_reason = "skipped_by_owner" if eligible or recover else "not_install_time"
    if apply_defaults or recover or owner_draft is not None:
        draft = None if replay else owner_draft
        as_posted = keeps_posted(draft, allow_empty=allow_empty_pool, kept=kept)
        open_roles = _start_leaves_open(body, authored) if apply_defaults or not replay else set()
        preset, failure = await resolve_install_preset(
            current, subscriptions_connected=apply_defaults and subscriptions_connected, owner_draft=draft,
            select_model_settings=lambda found: _offered_models(found, current, open_roles),
            project_actor_settings=project_tiers, add_reviewers=replay or (apply_defaults and not as_posted),
            left_out=left_out, recover_edits=not kept, kept=kept, seen=seen,
            generated_targets=None if kept or skip_presets else targets)
        if failure is not None:
            return failure.as_response()
        if apply_defaults:
            preset_reason = "applied"
            current.update(preset.model_settings)
            disk.update(preset.model_settings)
        elif owner_draft is not None:
            preset_reason = "configured_by_owner"
    project_tiers(current)  # the catalog, judgements and projection below read the same tiers

    if not has_startup_ready_provider(current):
        return unsaved_error("The connected accounts do not provide a Main model. Connect ChatGPT, an API provider, or a local model.",
                             400, code="model_source_unavailable")
    if preset is not None:
        try:
            if owner_draft is None or replay:
                preset = preset_saving(preset, _preview_catalog(preset, current, False, left_out, skip_presets))
                if replay and preset.available_subagents != serialize_configured_subagents(owner_draft):
                    return unsaved_error(f"The generated list changed. {refresh}", 400, code="invalid_onboarding_settings")
        except ValueError as exc:
            return unsaved_error(str(exc), 400, code="invalid_onboarding_settings")
        current.update(preset_fields := preset.settings_keys(include_marker=apply_defaults))
        disk.update(preset_fields)
        if recover:
            preset = None  # Preserve the skipped subscription preset's response.

    roster = agent_catalog_view(current).get(SUBAGENTS_SETTING)
    pool_error = review_pool_save_judgement(roster, old_settings, allow_empty=allow_empty_pool)
    if pool_error:
        return unsaved_error(pool_error, 400, code="empty_review_pool")
    if disk.get(SUBAGENTS_SETTING):  # the older review lanes give way to a roster this save brings, as in Settings
        current.pop(REVIEW_LANES_KEY, None)
        disk[REVIEW_LANES_KEY] = None

    # The completion facts ride in the SAME write, whatever the preset did (a completion that connected nothing still
    # closes the window); whether a first state is to come is read before this write and the supervisor it starts.
    drive = request_drive_root(request)
    ids, shown = body.get("starter_skills"), body.get("starter_sources")
    if moved := moved_source_tokens(ids, shown, current):
        # Each tick is bound to the source this page showed it from; one changed meanwhile is asked again, never
        # installed from the newer source on the old tick. The write's own precondition covers a change racing it.
        return unsaved_error(STARTER_SOURCE_CHANGED, 409, code="starter_source_changed", items=moved)
    disk.update(facts := completion_facts(body, attempt_id, first_state_pending=first_state_due(drive)))
    current.update(facts)
    # If this process exits after the save, the successor must see the first committed Reset choice, even [].
    consent = None  # the Finish's connection cards, noted inside its one write (``FinishConsent``)
    selection = reset_selection_for_completion(drive, old_settings, ids, settings=current, shown=shown)
    if cards := body.get("connections"):
        from ouroboros.onboarding_connections import FinishConsent, selected_reset_cards
        from ouroboros.skill_starter import read_marker, reset_governs

        reset_id = read_marker(drive).get("reset_id")
        if not reset_id and reset_governs(drive, old_settings):
            # The Reset's offer marker is gone but its receipt or committed choice is not: never an ordinary card.
            return unsaved_error("This Reset is no longer accepting connection cards.",
                                 409, code="onboarding_state_changed")
        consent = FinishConsent(drive, None, cards, current)  # an ordinary Finish: replaces the same skills' cards
        if reset_id:
            chosen = json.loads(selection) if selection and selection != old_settings.get(RESET_SELECTION_SETTING) else {}
            if chosen.get("reset_id") != reset_id:
                # A headless default that claimed this offer: the card is refused, never applied or dropped (a
                # read-only check; nothing is written outside the settings lock), like the ticks' own refusal.
                claimed = bool(reset_claim_refusal(drive, "", old_settings, explicit=True))
                refusal = _CLAIMED_CARD if claimed else "This Reset is no longer accepting connection cards."
                return unsaved_error(refusal, 409, code="onboarding_state_changed")
            if not selected_reset_cards(drive, cards, ids, current):
                return unsaved_error("A Reset connection card requires its selected built-in skill.", 400)
            chosen["connection_receipt"] = uuid.uuid4().hex  # minted here, even for identical drafts
            selection = json.dumps(chosen, ensure_ascii=False, separators=(",", ":"))
            consent = FinishConsent(drive, chosen, cards, current)
    if selection:
        disk[RESET_SELECTION_SETTING] = selection
    pending_mode = normalize_runtime_mode(current.get("OUROBOROS_RUNTIME_MODE"))
    active_mode = get_runtime_mode()
    boundary = CommitBoundary()
    excluded = _left_to_access(declared, authored, current)
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, normalize_model_role_options
    from ouroboros.settings_launch_inputs import has_role_map_layer

    if TIERS_READ_FIELD in body:  # an unchanged echo keeps the saved option layer
        excluded.update(key for key in (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY)
                        if has_role_map_layer(stored, key) and key in disk
                        and normalize_model_role_options(key, disk[key])[1] == saved_settings[key])
    if not tiers_chosen:
        excluded.add(MODEL_PROCESSING_PREFERENCES_KEY)  # an echoed tier map keeps the old source
    written = {key: value for key, value in disk.items() if value is not None and key not in excluded}
    dropped = {key for key, value in disk.items() if value is None}

    def _complete_locked(request: Request, _body: Any) -> JSONResponse:
        # Persist, error mapping and audit share settings._run_settings_writer's deadline. It reports
        # settings_busy on lock timeout and saved: null if the write or its post-commit effects outlive the wait.
        if MONTHLY_BUDGET_KEY in written:
            # The money part's own two steps, as a Settings save takes them: the count of the month comes before the
            # settings lock. The zone is the page's, which Start names of itself (``client_surface``).
            month = {MONTHLY_BUDGET_KEY: written[MONTHLY_BUDGET_KEY],
                     BUDGET_TIMEZONE_KEY: (normalize_client_surface(body.get(SURFACE_FIELD)) or {}).get("timezone")}
            if (refusal := month_refusal(request, month)) is not None:
                return refusal
            settle_month(dict(stored), month, written, (), dropped)
        try:
            installed = _persist(
                request, old_settings, DecidedSettings(written, dropped),
                apply_defaults or (eligible and recover), boundary, read_fingerprint, condition or None, consent=consent,
                explicit_choice=ids is not None,  # the owner's own ticks: never dropped for a claimed offer
                recovery=recovery,
            )
            # The committed completion is audited before any post-commit effect that could still fail.
            _owner_audit(request, "onboarding_complete", {
                "runtime_mode": pending_mode,
                "preset": preset_reason,
                "preset_harnesses": list(preset.connected) if preset else [],
                "subscriptions_connected": subscriptions_connected, "left_out": list(left_out),
            })
            boundary.at("starter skills scheduling")
            after_onboarding(drive, ids, reset_settings=installed)
        except SettingsDocumentBusy:
            raise
        except Exception as exc:
            if boundary.committed:
                # The transaction LANDED; a post-save step did not. Saying
                # "nothing was saved" here would send the owner back through an
                # onboarding that is already complete (BIBLE P1).
                return post_commit_failure_response(exc, boundary)
            if isinstance(exc, SettingsDocumentUnreadable):
                return unsaved_error(str(exc), 409, code="settings_unreadable")
            from ouroboros.settings_integrity import SettingsPublicationRefused
            if isinstance(exc, SettingsPublicationRefused):
                # The physical publication boundary refused before any byte landed: reuse
                # the owner writer's typed mapping (reset_interrupted / its own cause),
                # never an untyped 500 and never a post-save step.
                return settings_write_refusal(exc)
            if isinstance(exc, SettingsChangedElsewhere) and condition:
                # Only ask to reload helpers if their guard moved. A connection can have its own refusal.
                try:
                    live, document = _setup_read()
                except SettingsDocumentUnreadable as unreadable:
                    return unsaved_error(str(unreadable), 409, code="settings_unreadable")
                now = setting_tokens(document, tuple(condition), effective=live)
                if now.get(MODEL_PROCESSING_PREFERENCES_KEY) != condition.get(MODEL_PROCESSING_PREFERENCES_KEY):
                    return unsaved_error(TIERS_CHANGED, 409, code=TIERS_CODE)
                if any(not setting_token_matches(key, now.get(key), condition) for key in ASSIGNMENT_KEYS):
                    return unsaved_error(ASSIGNMENTS_CHANGED, 409, code=ASSIGNMENTS_CODE)
            if isinstance(exc, SettingsPreconditionFailed):
                return unsaved_error(str(exc), 409, code="onboarding_state_changed")
            from ouroboros.onboarding_connections import ConsentNotRecorded
            if isinstance(exc, ConsentNotRecorded):  # a shown code whose consent cannot be noted saves nothing
                return unsaved_error("The connection shown in setup could not be recorded, so nothing was saved. "
                                     "Try finishing setup again.", 503, code="connection_not_recorded")
            if isinstance(exc, BindingRefused):
                return unsaved_error(str(exc), 400, code="invalid_onboarding_settings")
            # The typed refusals every settings writer shares: unreadable, locked (skipping presets needs this lock
            # too: no can_skip), the deployment's policy, and what a server engine would receive (remote_recipients).
            if (refusal := settings_write_refusal(exc)) is not None:
                return refusal
            if isinstance(exc, PermissionError):
                return unsaved_error(str(exc), 403)
            log.exception("onboarding completion failed")
            return unsaved_error(f"{type(exc).__name__}: {exc}", 500)
        finally:
            if consent and boundary.committed and not consent.selection:
                consent.saved()  # an ordinary consent settles once its write landed and released its lock

        offer = offer_first_restart(request, pending_mode if eligible and active_mode != pending_mode else "")
        payload: Dict[str, Any] = {
            "ok": True,
            "status": "saved",
            "runtime_mode": pending_mode,
            "restart_required": active_mode != pending_mode,
            "preset": {
                "applied": preset is not None,
                "reason": preset_reason,
                "harnesses": list(preset.connected) if preset else [],
                "receipt": dict(preset.receipt) if preset else {},
            },
        }
        return JSONResponse(payload, headers=offer)

    # Lazy, in the direction ``_persist`` already imports (settings.py imports
    # nothing from this module).
    return await _run_settings_writer(recorded_attempt(attempt_id, boundary, _complete_locked), request, body)


__all__ = [
    "PRESET_UNVERIFIED_MESSAGE", "PresetFailure", "api_onboarding_complete", "api_onboarding_model_catalog",
    "api_onboarding_subagents_preview",
    "install_is_unconfigured", "preset_eligible", "resolve_install_preset", "subscription_routable_harnesses",
    "verified_harness_discoveries",
]
