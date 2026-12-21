"""Read-side Claudexor browser envelopes, re-exported by gateway.contracts.

Shared facet types live here so the passive reader and the public contract
facade depend on one acyclic owner. These types describe, not validate, JSON.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    from typing import Literal, NotRequired, TypedDict
except ImportError:  # Python 3.10
    from typing_extensions import Literal, NotRequired, TypedDict

ClaudexorReadState = Literal["ok", "not_read", "failed"]


class ClaudexorStatusReads(TypedDict):
    """Independent status facets: harnesses/catalog, profiles/accounts and quota.
    ok means authoritative (including empty); not_read means never asked, including
    a discovery failure before fan-out, or an answer discarded as older than a confirmed
    account write, a settled or missing sign-in job or a newer held read; failed
    means no usable answer to a read. The login-eligibility filter (the catalog's
    setupLogin, or the manifests when the catalog is not current evidence) fails
    open and is not a reported facet."""

    catalog: ClaudexorReadState
    accounts: ClaudexorReadState
    quota: ClaudexorReadState


class ClaudexorPassiveReadError(TypedDict):
    """Safe read failure: fixed code, optional HTTP 400–599; no upstream prose."""

    code: str
    status_code: NotRequired[int]


class ClaudexorStatusResponse(TypedDict, total=False):
    """``GET /api/claudexor/status`` — owned-daemon lifecycle plus the daemon's
    own catalog/account/quota truth, each stamped with its read state. Read-only;
    never spawns the daemon (waking it is the owner-initiated POST)."""

    daemon: Dict[str, Any]
    config_dir: str
    harnesses: List[Dict[str, Any]]
    # Full Accounts adds profiles.login_capable_harnesses (list[str] | None):
    # login eligibility from the catalog's setupLogin (the manifests when the
    # catalog is not current evidence); None retains the unread fail-open.
    # A saved subscription account is NOT in this list: it keeps its own row
    # (per profile, by credential_kind) while the list stays the capability,
    # so an api_key profile of the same harness gains no sign-in from it.
    profiles: Dict[str, Any]
    quota: List[Dict[str, Any]]
    quota_absences: List[Dict[str, Any]]
    resources: List[Dict[str, Any]]  # Engine resource facets retain decimal strings, units and independent observation times.
    availability_scope: Dict[str, Any]  # Optional engine binding {model, requestKind, basis: quota_block}; model is a string or null, requestKind text or image.
    resource_capabilities: Dict[str, bool]  # Catalog-negotiated read, refresh, reset and inspect_reset operations.
    resource_capabilities_read: ClaudexorReadState  # Operations-catalog evidence, independent of reads.catalog (agent capabilities).
    reads: ClaudexorStatusReads
    # True when this read's roster is the unified account model (named rows, routing in
    # `profiles.accountPools`); a pre-unified roster fails `accounts` as `account_model_unsupported`.
    unified_accounts: bool
    # Per facet: `observed_at`, `stale`, `error`; a failed or unasked facet serves its last read (stale).
    facets: Dict[str, Dict[str, Any]]
    subagent_last_delegation: Dict[str, Any]
    error: str


class ClaudexorQuotaResponse(TypedDict):
    """``GET /api/claudexor/status?view=quota`` — passive roster/quota projection."""

    view: Literal["quota"]
    profiles: Dict[str, Any]
    quota: List[Dict[str, Any]]
    quota_absences: List[Dict[str, Any]]
    resources: NotRequired[List[Dict[str, Any]]]
    availability_scope: NotRequired[Dict[str, Any]]
    unified_accounts: bool
    reads: ClaudexorStatusReads
    # A pre-unified roster: accounts `failed` with read_errors.accounts.code `account_model_unsupported`.
    read_errors: Dict[Literal["discovery", "accounts", "quota"], ClaudexorPassiveReadError]
    timings_ms: Dict[str, int]


class ClaudexorAccountCredit(TypedDict):
    """One login account's paid-continuation consent for this installation. ``payerId`` is the engine's opaque
    subscriber-and-account id (never an address); ``enabled`` is the saved consent for this exact client, account
    and payer, and ``revision`` changes with it. ``eligible``: a candidate paid reserve while the text window is
    spent, not a promise about one model. ``reason``: a diagnostic code or null, never a quota."""

    harnessId: str
    profileId: str
    mode: Literal["native_credits", "provider_managed"]
    payerId: Optional[str]
    payerLabel: Optional[str]
    enabled: bool
    revision: Optional[str]
    eligible: bool
    reason: Optional[str]


class ClaudexorAccountCredits(TypedDict):
    """Engine ``GET``/``PATCH /v2/account-credits`` for this installation's ``client``, relayed."""

    client: str
    accounts: List[ClaudexorAccountCredit]


class ClaudexorAccountCreditsPatchRequest(TypedDict):
    """``PATCH /api/owner/claudexor/account-credits``: exact account, payer and revision (also to revoke).
    ``client`` is supplied by the host, never by the caller."""

    harnessId: str
    profileId: str
    payerId: str
    revision: str
    enabled: bool
