"""Product-management envelopes beside ``contracts.py`` (skills, marketplaces, agent accounts, local model,
MCP, model catalog, updates, core control): descriptive TypedDicts. Account routes relay the bundled Claudexor engine's own API v2 objects
(protocol major 3, release pinned in ``ouroboros/claudexor_runtime_pin.json``, source https://github.com/razzant/claudexor), named by their engine schema type."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from ouroboros.gateway.claudexor_contracts import ClaudexorStatusResponse
from ouroboros.gateway.reference_contracts import ReplyExcerpt
from ouroboros.gateway.skill_mcp_contracts import SkillMcpServerFact
from ouroboros.gateway.widgets import ExtensionLiveSnapshot
from ouroboros.gateway.contributions import UiContributionsResponse

try:  # Python 3.11+
    from typing import Literal, NotRequired, Required, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import Literal, NotRequired, Required, TypedDict  # type: ignore[assignment]


# --- Skills and extensions ---------------------------------------------------------------------

class ExtensionHealthChangedOutbound(TypedDict):
    """Invalidates the Skills listing; the frame carries no health data."""

    type: Literal["extension_health_changed"]


class InstalledSkill(TypedDict, total=False):
    """One ``GET /api/extensions`` ``skills`` row, sorted by name; a name two skills claim gives one
    not-live row each (``identity_collision``). ``live_reason`` says why a skill is or is not live."""

    name: Required[str]
    type: Required[str]  # instruction | script | extension
    version: Required[str]
    description: Required[str]
    enabled: Required[bool]
    permissions: Required[List[str]]
    conflicts: Required[List[str]]
    load_error: Required[Optional[str]]
    is_self_authored: Required[bool]
    source: Required[str]  # native | clawhub | ouroboroshub | external | self_authored | user_repo
    content_hash: Required[str]  # the revision every expected_content_hash names
    payload_root: Required[str]  # skills/<bucket>/<dir>, or ""
    manifest_file: str  # the manifest the loader parsed; "" when none was readable (permissions/grants are then a placeholder); legacy hosts may omit it
    installed_at: Required[str]
    removal: str  # uninstall | delete | "": the server's available removal action
    review_status: str  # clean | warnings | blockers | pending
    review_stale: bool
    review_gate: Dict[str, Any]  # {status, stale, executable_review, blocking_reason, review_enforcement, summary, author_accepted?, author_disposition?, preflight_failed?, preflight_failed_stale?}
    author_disposition: Dict[str, Any]
    reviewed_content_hash: str
    executable_review: bool
    review_profile: str
    owner_attestable: Optional[bool]
    submit_hub: Dict[str, Any]  # {visible, publication_ready, task_start_allowed, disabled, state, reason, needs_key}: three separate checks; state, disabled and reason explain them, needs_key names a setting whose absence refuses
    conflict: Optional[Dict[str, Any]]  # {code: "skill_conflict", skills, omitted}
    desired_live: bool
    live_loaded: bool
    live_reason: str
    retained_companions: Dict[str, str]  # registered names awaiting confirmed exit, with supervisor reasons
    process: str  # "", server or worker
    server_reconcile: str
    health_regressed: bool
    last_known_good: Optional[Dict[str, Any]]
    health_observations: Dict[str, Any]
    tool_count: int  # live registered extension tools for this skill (0 when none or not live)
    dispatch_live: bool
    schemas_at_start: bool  # extension skills only: whether OUROBOROS_STANDING_TOOLS pins its schemas from task start (Low/Max)
    standing_pin_token: str  # extension skills only: canonical unambiguous ext_<slug> pin token for OUROBOROS_STANDING_TOOLS
    standing_name_collides: bool  # extension skills only: true when skill name matches a built-in tool or reserved namespace
    review_findings: List[Dict[str, Any]]
    skill_review: Dict[str, Any]  # {} or {current, history, history_omitted}; history_omitted counts unprojected records
    # Declared secret fields (manifest ``secret_fields``) and whether each holds a value now, never the value:
    # {fields: [{id, key, state: configured | missing | unknown}]}; null for a skill that declares none.
    secret_config: Optional[Dict[str, List[Dict[str, str]]]]
    grants: Dict[str, Any]  # requested/granted/missing keys and permissions, all_granted, usable
    mcp_servers: List[SkillMcpServerFact]  # absent on identity-collision rows
    published: Optional[Dict[str, Any]]  # {slug, version, content_hash, repository, pr_number, pr_url, published_at} of the Hub publication receipt; null without a valid one
    published_malformed: bool
    presence_runtime: Dict[str, Any]  # a reviewed presence profile's runtime choice
    provenance: Dict[str, Any]  # a ClawHub install record
    identity_collision: bool
    collision_row_id: str  # display identity for one colliding directory, never an operation target
    # Install record and cached update facts; see CLIENT_CONTRACT §11.
    install: Optional[Dict[str, Any]]
    source_key: Optional[str]  # opaque key of the original install origin; null when unknown
    registry_slug: str  # a registry-origin install's full slug, namespace kept; absent otherwise
    title: str  # its manifest's title, else its first place label; "" none
    widget_title: str  # the title its manifest's widget declares (ui_tab.title); "" none
    search_names: List[str]  # other full names for search (place labels, this folder's live widget headers, a ClawHub row's registry name); absent: none
    connects: List[str]  # the services it connects ("Slack"), [] none
    icon: Dict[str, str]  # its icon_spec; {} the fallback
    category: List[str]  # the category ids of the entry presenting it (catalog_id), [] none
    catalog_id: Optional[str]  # <source_id>/<name> of the item listing its own source's entry, read at the address its record names (never another source's, nor a reused id's other repository); null: none, no catalog sheet
    catalog_title: str  # that entry's title; absent: none
    # A deployment policy requires this name: the server's requirement row with its when_unmet (client
    # SettingsDeploymentRequirement); the switch is the organization's and no removal, update or repair is offered.
    deployment: Dict[str, Any]
    # An extension under an execution domain (deployment_extensions.trust_state): {state: trusted | untrusted,
    # reason: not_delivered | elsewhere | changed, detail, administered}; administered: its doors refuse all but Off.
    trust: Dict[str, Any]


class ExtensionsIndexResponse(UiContributionsResponse, total=False):
    """``GET /api/extensions``: every installed skill and what the extension loader has live.
    A passive read: no network, no repair. ``deployment`` (managed, with required extensions only) is
    ``{when_unmet, required}``: every requirement as the server observes it, a missing package included."""

    skills: Required[List[InstalledSkill]]
    live: Required[ExtensionLiveSnapshot]
    deployment: Dict[str, Any]


class ExtensionManifestResponse(TypedDict, total=False):
    """``GET /api/extensions/{skill}/manifest``: the loaded manifest and the same review facts as
    an ``InstalledSkill`` row."""

    name: Required[str]
    manifest: Required[Dict[str, Any]]  # name, description, version, type, entry, permissions, ...
    enabled: Required[bool]
    content_hash: Required[str]
    load_error: Required[Optional[str]]
    review_status: str
    review_stale: bool
    review_gate: Dict[str, Any]
    author_disposition: Dict[str, Any]
    reviewed_content_hash: str
    executable_review: bool
    review_profile: str
    owner_attestable: Optional[bool]
    submit_hub: Dict[str, Any]


class ExtensionSettingsSectionResponse(TypedDict):
    """``GET /api/extensions/{skill}/settings_section``; an unknown skill has no sections."""

    skill: str
    sections: List[Dict[str, Any]]  # {skill, section_id, title, render, key}


class SkillToggleRequest(TypedDict):
    """``POST /api/skills/{skill}/toggle``. ``enabled`` is a boolean, or 0/1, or one of the strings
    1, true, yes, on, 0, false, no, off. Repeating it is harmless."""

    enabled: Union[bool, int, str]
    expected_content_hash: NotRequired[str]  # the revision shown; a different live one answers 409


class SkillRevisionRequest(TypedDict, total=False):
    """A body naming the skill revision the owner saw (``POST /api/owner/skills/{skill}/attest-review``)."""

    expected_content_hash: str


class SkillReviewRequest(TypedDict, total=False):
    """``POST /api/skills/{skill}/review``: no body (or ``{}``) reviews the current bytes. Both fields
    together continue stopped seats of one earlier Skills-page review on that review's recorded bytes,
    each ``{seat_id, operation_id}`` exactly as its history row's ``continuable_seats`` names it; any
    other body answers 400 before a job or a send. A changed payload gains no verdict from it."""

    review_reference: Dict[str, Any]  # {record_id, content_hash} of that review
    continue_seats: List[Dict[str, str]]


class SkillGrantRequest(TypedDict, total=False):
    """``POST /api/skills/{skill}/grants``: the first present of ``items``, ``keys`` or ``granted_keys``;
    each item a key or permission name, or ``{value|key|permission|name}``. Only what the current
    manifest requests is grantable; a repeat merges into the saved grants."""

    items: List[Any]
    keys: List[Any]
    granted_keys: List[Any]
    expected_content_hash: str
    enable_after_grant: bool  # explicit Enable intent stays in this same lifecycle job


class SkillDeleteRequest(TypedDict, total=False):
    """``POST /api/skills/{skill}/delete``: only an external or self-authored skill, at exactly
    ``skills/external/<name>``. It removes the payload and the skill's state; a repeat answers 404."""

    payload_root: str  # default skills/external/<name>
    expected_content_hash: str


class SkillToggleResponse(TypedDict, total=False):
    """``POST /api/skills/{skill}/toggle`` success. A refusal answers ``SkillActionRefusal``; a
    toggle with an ``extension_action`` also broadcasts ``extension_lifecycle`` when its job ends.
    Enabling installs missing packages; when that outlasts the answer bound the body is
    ``{skill, ok, pending: true, job_id, message}`` with no ``enabled`` yet: follow the job on
    ``GET /api/skills/lifecycle-queue``."""

    skill: Required[str]
    ok: bool
    pending: bool
    job_id: str
    message: str
    enabled: bool
    review_status: str
    review_stale: bool
    review_gate: Dict[str, Any]
    executable_review: bool
    grants: Dict[str, Any]
    extension_action: Optional[str]  # extension_loaded | extension_unloaded | ... ; null for non-extensions
    extension_reason: Optional[str]
    load_error: Optional[str]  # as SkillReconcileResponse: an unfinished repair's words, the switch staying On
    retained_companions: Dict[str, str]
    process: str
    server_reconcile: str


class SkillActionRefusal(TypedDict, total=False):
    """A refused owner action on one skill; the HTTP status repeats ``status_code`` (404 unknown
    skill; 409 a changed revision, a conflict, a review that cannot run or missing grants; else
    400). Current facts are optional; a revision-guard refusal includes no revision, so
    re-read the installed-skill index before another action."""

    ok: bool
    error: Required[str]
    status_code: int
    skill: str
    code: str
    detail: str
    source: str
    content_hash: str
    review_status: str
    review_stale: bool
    review_gate: Dict[str, Any]
    executable_review: bool
    grants: Dict[str, Any]
    conflict: Dict[str, Any]
    deps_status: str
    enabled: bool
    extension_action: Optional[str]
    extension_reason: Optional[str]
    retained_companions: Dict[str, str]  # a failed Enable's pending exits, as SkillToggleResponse
    process: str
    server_reconcile: str
    load_error: Optional[str]
    allowed_keys: List[str]
    allowed_permissions: List[str]
    rejected_items: List[str]


class SkillDaemonsResponse(TypedDict):
    """``GET /api/skills/daemons``: companion processes, keyed ``<skill>:<name>``."""

    companions: Dict[str, Dict[str, Any]]  # {skill_name, name, pid, returncode, ports, retiring, ...}


class SkillLifecycleJob(TypedDict, total=False):
    """One job of the skill lifecycle lane; ``status``: queued, running, succeeded, failed or cancelled."""

    id: Required[str]  # skill-job-<32 hex>
    kind: Required[str]
    target: Required[str]
    source: str
    status: Required[str]
    message: str
    error: str
    dedupe_key: str
    chat_id: int
    group_id: str
    task_id: str
    root_task_id: str
    origin_task_id: str
    origin_root_task_id: str
    presentation_owner_task_id: str
    chat_task_id: str
    queued_at: str
    started_at: str
    finished_at: str
    age_seconds: float
    stale: bool
    stale_reason: str
    recovery_hint: str


class SkillLifecycleQueueResponse(TypedDict):
    """``GET /api/skills/lifecycle-queue``: the running job and the recent ones (at most 80, oldest
    first, kept in memory only). Poll it, or follow the ``skill_lifecycle`` progress rows."""

    active: Optional[SkillLifecycleJob]
    events: List[SkillLifecycleJob]


class SkillReviewResponse(TypedDict, total=False):
    """``POST /api/skills/{skill}/review`` (200 once the review ran, which takes minutes) and
    ``POST /api/owner/skills/{skill}/attest-review`` (200 when ``ok``, else 409). A missing skill or
    a review already running for the same revision answers ``status: "pending"`` with ``error``; for
    a running review ``job_id`` names it. A conflicting revision or continuation record returns 409 with
    ``busy_content_hash``. ``GET /api/skills/{skill}/review-history/{job_id}`` reads a finished review."""

    skill: Required[str]
    status: Required[str]  # clean | warnings | blockers | pending
    content_hash: str
    busy_content_hash: str
    panel: Dict[str, Any]
    turn_on_when_ready: str
    dispatch_refusal_code: str
    code: str
    awaiting_checkpoint: bool
    started_at: str
    progress: Dict[str, Any]  # running: rounds, total_tokens and total_usd of the calls settled so far; priced_usd beside a null total_usd
    total_usd: Optional[float]  # finished: the wave's complete bill; running: progress.total_usd; null when unknown, never the upper bound
    total_tokens: Optional[int]
    other_author: bool
    rejoin_record: bool
    error: str
    ok: bool  # attest only
    status_code: int  # attest refusal only
    pending: bool  # attest: the job outlasted the answer bound; review: the wave is still open (author left)
    message: str  # attest only, with pending
    reviewer_models: List[str]
    review_profile: str
    findings: List[Dict[str, Any]]
    raw_actor_records: List[Dict[str, Any]]
    advisory_result: Any
    review_gate: Dict[str, Any]
    executable_review: bool
    auto_flow: Any
    auto_granted_keys: List[str]
    requested_keys: List[str]
    auto_granted_permissions: List[str]
    requested_permissions: List[str]
    deps_status: str
    deps_error: str
    extension_action: Optional[str]
    extension_reason: Optional[str]
    extension_process: str
    extension_server_reconcile: str
    extension_load_error: Optional[str]
    extension_live_loaded: Optional[bool]
    record_id: str  # the review's ledger record
    reused: bool  # a settled record of the same subject answered at $0
    paid: bool
    seats: List[Dict[str, Any]]
    governance: Dict[str, Any]
    continuable_seats: List[Dict[str, Any]]  # this review's stopped seats its own author may continue
    continuation_unavailable: List[Dict[str, Any]]  # checked gaps (seat, operation, run, reason, message)
    job_id: str
    job_status: str
    group_id: str
    review_round: int
    snapshot_attempt: int
    snapshot_revised: bool
    task_id: str
    root_task_id: str
    origin_task_id: str
    origin_root_task_id: str
    presentation_owner_task_id: str
    chat_id: int
    source: str
    terminal_reason: str
    executions: List[Dict[str, Any]]


class SkillReviewHistoryDetailResponse(TypedDict):
    """``GET /api/skills/{skill}/review-history/{job_id}``: one terminal review rendered as markdown
    (a 404 is final; a 503 is a retryable read failure)."""

    markdown: str
    status: str
    content_hash: str
    job_status: str


class SkillReconcileResponse(TypedDict):
    """``POST /api/skills/{skill}/reconcile``: bring one extension's live state in line with its
    saved state (the desktop launcher calls it after a restart). Broadcasts ``extension_lifecycle``
    when an action ran."""

    skill: str
    extension_action: Optional[str]
    extension_reason: Optional[str]
    live_loaded: bool
    load_error: Optional[str]
    retained_companions: NotRequired[Dict[str, str]]  # may coexist with a separate load error
    process: str
    server_reconcile: str


# --- Marketplaces ------------------------------------------------------------------------------

class MarketplaceSkillSummary(TypedDict, total=False):
    """A catalog row. ClawHub rows carry the registry's fields (``badges`` and ``stats`` pass through
    as the registry sends them); OuroborosHub rows add ``source``, ``sanitized_name`` (the local
    name it installs as) and ``identity_conflict``."""

    slug: Required[str]
    display_name: str
    summary: str
    description: str
    latest_version: str
    versions: List[Any]
    license: str
    homepage: str
    os: List[str]
    requires_env: List[str]
    requires_bins: List[str]
    primary_env: str
    install_specs: List[Any]
    badges: Dict[str, Any]
    stats: Dict[str, Any]
    is_plugin: bool
    source: str
    sanitized_name: str
    identity_conflict: bool


class MarketplaceInstalledSkill(TypedDict, total=False):
    """One row of a marketplace's ``installed`` list; ClawHub rows add their install ``provenance``."""

    name: Required[str]
    type: str
    version: str
    review_status: str
    review_stale: bool
    review_gate: Dict[str, Any]
    executable_review: bool
    review_findings: List[Dict[str, Any]]
    enabled: bool
    load_error: Optional[str]
    grants: Dict[str, Any]
    payload_root: str
    provenance: Dict[str, Any]


class ClawHubPreviewResponse(TypedDict):
    """``GET /api/marketplace/clawhub/preview/{slug}``: registry metadata only; nothing is downloaded."""

    slug: str
    version: str
    summary: MarketplaceSkillSummary
    metadata_only: bool
    adapter: Dict[str, Any]  # {ok, metadata_only, warnings, blockers}
    staging: Dict[str, Any]  # {is_plugin}


class MarketplaceInstallRequest(TypedDict):
    """``POST /api/marketplace/clawhub/install``. Installing reviews the skill unless ``auto_review``
    is false; an existing skill is replaced only with ``overwrite``."""

    slug: str
    version: NotRequired[str]
    auto_review: NotRequired[bool]  # default true
    overwrite: NotRequired[bool]  # default false


class MarketplaceUpdateRequest(TypedDict, total=False):
    """``POST /api/marketplace/clawhub/update/{name}``."""

    version: str


class MarketplaceInstallResponse(TypedDict, total=False):
    """ClawHub install or update result. An install keeps ``ok`` true when review finds blockers (the
    skill is installed but cannot run); a dependency failure gives ``ok: false`` and rolls back."""

    ok: Required[bool]
    sanitized_name: str
    error: Optional[str]
    target_dir: str
    summary: Optional[MarketplaceSkillSummary]
    archive: Dict[str, Any]  # {sha256, size_bytes, version}
    adapter: Dict[str, Any]
    review_status: str
    review_findings: List[Dict[str, Any]]
    review_error: str
    deps_status: str
    deps_error: str
    deps_fingerprint: str
    provenance: Dict[str, Any]


class MarketplaceUninstallResponse(TypedDict):
    """Uninstall result; a repeat answers 400 (not installed)."""

    ok: bool
    sanitized_name: str
    error: Optional[str]


class MarketplaceSearchResponse(TypedDict, total=False):
    """``GET /api/marketplace/clawhub/search``: a text search (``q``) or, without ``q``, a registry
    browse paged by ``cursor``/``next_cursor``. ``limit`` echoes the request."""

    query: str
    sort: str
    limit: Any
    offset: int
    cursor: Optional[str]
    next_cursor: Optional[str]
    official: bool
    registry_path: str
    registry_attempts: List[Dict[str, Any]]
    registry_warnings: List[str]
    registry_empty: bool
    count: Required[int]
    results: Required[List[MarketplaceSkillSummary]]


class MarketplaceInstalledResponse(TypedDict):
    """``GET /api/marketplace/{clawhub|ouroboroshub}/installed`` (the hub route remains frozen)."""

    count: int
    skills: List[MarketplaceInstalledSkill]


class HubPublicationClearRequest(TypedDict):
    """Forget a publication receipt; ``expected_published`` is the receipt as shown (409 if it changed)."""

    expected_published: Dict[str, Any]


class HubPublicationClearResponse(TypedDict):
    ok: bool
    sanitized_name: str
    publication_cleared: bool  # false on a repeat: nothing was left to clear


# --- Agent accounts (the bundled Claudexor engine) ---------------------------------------------

class ClaudexorProblem(TypedDict):
    """An engine refusal relayed with its status: the engine's sentence, its code and the actions it
    asks for. A refusal without an HTTP answer from the engine is 503 ``{error}`` without ``code``."""

    error: str
    code: str
    required_actions: NotRequired[List[str]]


class ClaudexorMaintenanceProblem(TypedDict):
    """Engine or host problem: ``{code, message, retryable?, requiredActions?, context?}``.
    A pre-submit ``not_submitted`` covers this attempt only. After ``acceptance=unknown``,
    retain the original body and Idempotency-Key until the engine resolves that request."""

    error: Dict[str, Any]


class ClaudexorLoginJobProblem(TypedDict, total=False):  # A retryable terminal probe is a marked 503.
    """Typed job errors preserve engine prose/status/code and bounded actions
    (16 strings, 512 chars each). Covers absent jobs, input/reconcile conflicts,
    setup 400/409, terminal-probe 503 and Connect maintenance problems/context.
    Other unmarked transport/discovery failures use the generic proxy 503."""

    error: Required[str]
    code: str
    required_actions: List[str]
    context: Dict[str, Any]
    retryable: bool


class ClaudexorRestartRun(TypedDict):
    """One live engine run a restart ends. ``owner`` is ``ouroboros`` when this installation's
    own delegated-run records hold the run (or the run the engine started it for), else ``other``:
    another program's. ``task_id`` and ``kind`` are that record's task and category, "" for ``other``."""

    run_id: str
    state: Literal["queued", "running"]
    owner: Literal["ouroboros", "other"]
    task_id: str
    kind: str
    harness: str
    project: str
    started_at: str


class ClaudexorRestartRuns(TypedDict):
    """``known``: every count is exact. ``unattributed``: the engine listed ``total`` live runs and the
    own run records could not be read. ``unknown``: the engine did not list its runs (``error`` says
    why); ``ouroboros`` is then what the own records hold open and ``other`` is null. Null is a gap,
    never zero. ``items`` holds at most 50 rows, oldest first; ``items_omitted`` counts the rest."""

    status: Literal["known", "unattributed", "unknown"]
    total: Optional[int]
    ouroboros: Optional[int]
    other: Optional[int]
    error: Optional[str]
    items: List[ClaudexorRestartRun]
    items_omitted: int


class ClaudexorRestartWarning(TypedDict):
    """``engine_pin_below_serving``: this checkout pins an older engine than the one serving. Engine data only moves
    forward, so the pin cannot open what that engine served (a recovery-only answer proves no floor: it may refuse);
    ``message`` says what the restart's start runs: the kept copy of the release that served this data, or nothing."""

    code: str
    message: str
    pin_version: str
    serving_version: str


class ClaudexorRestartPreview(TypedDict):
    """``GET /api/claudexor/restart``: what Restart Claudexor would end and start, read now.
    ``engine``: ``{state: serving|not_answering|not_started, serving: {version, build_sha}|null,
    pin: {version, build_sha}|null, direction}``. ``model_calls``: ``{status: known|unknown, active,
    queued}``, the engine's model calls in flight; they end too and are not part of ``token``.
    ``token`` names the engine, the pin and exactly which runs end and whose they are."""

    engine: Dict[str, Any]
    runs: ClaudexorRestartRuns
    model_calls: Dict[str, Any]
    warnings: List[ClaudexorRestartWarning]
    token: str


class ClaudexorRestartRequest(TypedDict):
    """``POST /api/claudexor/restart``: the ``token`` of the preview the owner confirmed."""

    token: str


class ClaudexorRestartReceipt(TypedDict):
    """``stop`` is the engine stop's own outcome; ``unconfirmed`` means the old process may still run.
    ``serving`` says whether an engine answers after the start; false carries the start's ``error``.
    ``runs`` are the confirmed preview's counts ``{status, total, ouroboros, other}``."""

    stop: Literal["stopped", "nothing_to_stop", "unconfirmed"]
    serving: bool
    error: Optional[str]
    runs: Dict[str, Any]


class ClaudexorRestartResponse(TypedDict):
    """The restart happened: its receipt and the status read after it."""

    status: ClaudexorStatusResponse
    restart: ClaudexorRestartReceipt


class ClaudexorRestartProblem(TypedDict):
    """Nothing was stopped. 409 ``restart_preview_stale`` carries the fresh ``preview`` to confirm
    again; 409 ``restart_in_progress``; 503 carries the engine's typed code (``owner_restart``,
    ``attach_only_engine``)."""

    error: str
    code: str
    preview: NotRequired[ClaudexorRestartPreview]


class ClaudexorAccountTarget(TypedDict):
    harness: str
    profile_id: str


class ClaudexorSelectedProgram(TypedDict):
    """The selected invocation and its own version answer; never package metadata."""

    path: Optional[str]
    realPath: Optional[str]
    version: Optional[str]
    versionOutput: Optional[str]
    overrideEnv: Optional[str]
    overrideValue: Optional[str]


class ClaudexorProgramExecCommand(TypedDict):
    kind: Literal["exec"]
    command: str
    args: List[str]
    env: NotRequired[Dict[str, str]]


class ClaudexorProgramScriptCommand(TypedDict):
    kind: Literal["script"]
    url: str
    interpreter: str
    interpreterArgs: List[str]
    args: List[str]
    env: NotRequired[Dict[str, str]]


class ClaudexorProgramAction(TypedDict):
    """Engine capability and display-only plans; unavailable actions carry a reason."""

    available: bool
    reason: Optional[str]
    commands: List[ClaudexorProgramExecCommand | ClaudexorProgramScriptCommand]


class ClaudexorProgramActions(TypedDict):
    install: ClaudexorProgramAction
    update: ClaudexorProgramAction
    exactVersion: ClaudexorProgramAction


class ClaudexorNewestNotRead(TypedDict):
    status: Literal["not_read"]
    source: Optional[str]


class ClaudexorNewestAvailable(TypedDict):
    status: Literal["available"]
    source: str
    version: str
    observedAt: str


class ClaudexorNewestUnavailable(TypedDict):
    status: Literal["unavailable"]
    source: Optional[str]
    observedAt: str
    problem: Dict[str, Any]  # Engine ControlProblem, passed through.


class ClaudexorMaintenanceLatestTarget(TypedDict):
    kind: Literal["latest"]


class ClaudexorMaintenanceVersionTarget(TypedDict):
    kind: Literal["version"]
    version: str  # One exact vendor version; the engine validates its spelling.


class ClaudexorMaintenanceLatestReceiptTarget(ClaudexorMaintenanceLatestTarget):
    version: None


class ClaudexorMaintenanceRequest(TypedDict):
    """Latest runs the selected updater or installs when missing; version uses the vendor's
    exact-version command. The same Idempotency-Key (1–256 printable ASCII) and body rejoin."""

    harness: str
    target: ClaudexorMaintenanceLatestTarget | ClaudexorMaintenanceVersionTarget


class ClaudexorMaintenanceRequester(TypedDict):
    source: str
    requestId: Optional[str]


class ClaudexorMaintenanceScript(TypedDict):
    url: str
    size: int
    sha256: str


class ClaudexorMaintenanceCommand(TypedDict):
    binary: str
    args: List[str]
    env: Dict[str, str]
    script: Optional[ClaudexorMaintenanceScript]


class ClaudexorMaintenanceElsewhere(TypedDict):
    before: ClaudexorSelectedProgram
    after: ClaudexorSelectedProgram


class ClaudexorMaintenanceProfileCleanup(TypedDict):
    plannedPaths: List[str]
    removedPaths: List[str]


class ClaudexorMaintenanceOperation(TypedDict):
    """Full engine receipt, passed through. Acceptance is not completion; unconfirmed
    termination retains custody even when state is terminal. Outcome compares selected programs."""

    id: str
    harness: str
    state: Literal["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]
    phase: Literal["accepted", "preparing", "installing", "settled"]
    target: ClaudexorMaintenanceLatestReceiptTarget | ClaudexorMaintenanceVersionTarget
    requester: ClaudexorMaintenanceRequester
    installationHome: Optional[str]
    commands: List[ClaudexorMaintenanceCommand]
    profileCleanup: NotRequired[ClaudexorMaintenanceProfileCleanup]
    before: Optional[ClaudexorSelectedProgram]
    after: Optional[ClaudexorSelectedProgram]
    elsewhere: Optional[ClaudexorMaintenanceElsewhere]
    activeRunsAtStart: Optional[int]
    exitCode: Optional[int]
    outcome: Literal["changed", "not_changed", "changed_elsewhere", "unknown"]
    mutation: Literal["none", "applied", "unknown"]
    termination: Literal["not_applicable", "confirmed", "unconfirmed"]
    limitations: List[str]
    progress: List[str]
    problem: Optional[Dict[str, Any]]
    createdAt: str
    startedAt: Optional[str]
    finishedAt: Optional[str]


class ClaudexorMaintenanceEntry(TypedDict):
    """No host version ordering or ownership inference: the engine supplies every action."""

    harness: str
    selection: ClaudexorSelectedProgram
    newest: ClaudexorNewestNotRead | ClaudexorNewestAvailable | ClaudexorNewestUnavailable
    actions: ClaudexorProgramActions
    updateAvailable: Literal["yes", "no", "cannot_tell"]
    releaseNotesUrl: Optional[str]
    operation: Optional[ClaudexorMaintenanceOperation]
    observedAt: str


class ClaudexorMaintenanceInventory(TypedDict):
    """Engine inventory, unchanged: selected program, newest observation, actions and receipt."""

    observedAt: str
    harnesses: List[ClaudexorMaintenanceEntry]


class ClaudexorQuotaRefreshRequest(TypedDict, total=False):
    """``POST /api/claudexor/quota/refresh``: no body refreshes every account; ``target`` one."""

    target: ClaudexorAccountTarget


class ClaudexorRefreshAttempt(TypedDict):
    """Host transport attempt dates, not provider observation dates. ``reused``
    marks an identical attempt joined in flight; its dates stay original."""

    started_at: str
    completed_at: str
    reused: bool


class ClaudexorAccountResources(TypedDict, total=False):
    """Engine ControlAccountResourcesResponse (or the older ControlQuotaResponse),
    passed through with optional host refresh provenance. Provider dates are unchanged."""

    snapshots: Required[List[Dict[str, Any]]]
    absences: List[Dict[str, Any]]
    refreshed_at: str
    refresh_skipped: Any
    resources: List[Dict[str, Any]]
    refresh_attempt: ClaudexorRefreshAttempt


class ClaudexorAccountResetRequest(TypedDict):
    """``POST /api/claudexor/account-resets``, sent with a required ``Idempotency-Key`` header: the
    same key and body replay the same receipt. Keep both until the reset settles."""

    target: ClaudexorAccountTarget
    offer_id: str
    grant_id: NotRequired[str]


class ClaudexorAccountResetReceipt(TypedDict, total=False):
    """Engine ControlAccountResetResponse, passed through. Poll ``GET .../account-resets/{id}`` while
    ``state`` is running. ``outcome``: pending, reset, already_redeemed, already_used,
    nothing_to_reset, no_credit, not_eligible, cooldown, unavailable or unknown."""

    id: Required[str]
    request: Dict[str, Any]
    state: Required[str]  # running | completed
    created_at: str
    completed_at: Optional[str]
    outcome: str
    detail: str
    readback: Dict[str, Any]  # {state: pending|fresh|failed, attempted_at, detail}
    resources: Any


class ClaudexorLoginRequest(TypedDict):
    """``POST /api/claudexor/login``: start a subscription sign-in job (this can start the engine).
    Not idempotent: every call may create a new job, so never resend after a lost answer; the
    sign-in can be started again later."""

    harness: str
    profile_id: NotRequired[str]  # a named account; created if needed
    transport: NotRequired[Literal["client_pty"]]
    login_flow: NotRequired[str]  # codex only, for example device_auth


class ClaudexorLoginInputRequest(TypedDict):
    """``POST /api/claudexor/login/{job_id}/input``: one answer the job asked for."""

    value: str  # 1 to 1024 characters, sent as typed


class ClaudexorProfileEnabledResponse(TypedDict):
    """``PATCH /api/claudexor/credential-profiles/{harness}/{profile_id}``; re-read status for the effect."""

    ok: bool
    harness: str
    profile_id: str
    enabled: bool


class ReviewPoolResponse(TypedDict):
    """``GET /api/review-pool``: the review-eligible agent rows and what one review costs on each.
    A broken configuration answers a non-empty ``config_error`` with an empty pool."""

    limits: Dict[str, Any]
    catalog: Dict[str, Any]  # {present, enabled, rows, eligible}
    pool: List[Dict[str, Any]]  # {subagent_id, handle, route, effort, delivery, access, enabled, cost, ...}
    excluded: List[Dict[str, Any]]  # {subagent_id, reason}
    last_executions: Dict[str, Any]
    row_costs: Dict[str, Any]
    config_error: str
    migration: Optional[Dict[str, Any]]
    pool_without_credentials: List[Any]


# --- Local model, MCP and the model catalog ----------------------------------------------------

class ModelPriceTier(TypedDict):
    """Effective USD per 1M tokens above ``min_prompt_tokens`` until the next threshold is exceeded."""

    min_prompt_tokens: int
    input: float
    output: float


class ModelPrice(TypedDict, total=False):
    """A catalog's published token price, USD per 1M tokens; ``tiers`` only when input length changes it;
    ``cache_write`` only where the record states the prompt-cache write figure of the tier this install sends, with
    ``cache_write_ttl`` naming that tier (the resolved ``OUROBOROS_PROMPT_CACHE_TTL`` the catalog was read under)."""

    input: Required[float]
    output: Required[float]
    tiers: List[ModelPriceTier]
    cache_write: float
    cache_write_ttl: str


class ModelCatalogItem(TypedDict, total=False):  # the local row: `id` names it; its `value` is never a route
    """One selectable model. ``value`` is what a model setting stores: the raw id for OpenRouter,
    ``<provider_id>::<id>`` for another API provider, ``<kind>@<name>::<id>`` for a named API
    connection (its ``provider``/``provider_id`` = ``<kind>@<name>``, ``provider_label`` its
    picker label), ``claudexor::<source>=<model>`` for an agent account's model, which adds
    that account's facts. The local model's row says ``use_local``; its ``value`` is a label."""

    provider_id: Required[str]
    provider: Required[str]
    provider_label: str
    source: str
    id: Required[str]
    name: str
    value: Required[str]
    label: str
    source_id: str
    credential_profile_id: str
    account_fingerprint: str
    context_window: Any
    max_context_window: Any
    max_output_tokens: Any
    is_default: bool
    supported_options: Any
    reasoning_efforts: List[str]
    default_reasoning_effort: Optional[str]
    input_modalities: List[str]
    provenance: Any
    observed_at: Optional[str]
    availability: Any
    problem: Any
    processing: Any  # an agent row's engine-stated tiers, raw with their provenance: no proof of the account's or the rest
    # API rows: the host tiers their connection's transport can carry (``llm_attempt.processing_transport_modes``);
    # absent where unknown. A transport fact, never the model's or the key's support.
    processing_transport: List[Literal["standard", "fast", "economy", "ultrafast"]]
    use_local: bool
    price: ModelPrice  # OpenRouter rows only, when the catalog states a whole token price (llm_pricing.openrouter_catalog_price)
    price_condition: str  # DeepSeek rows whose published entry prices them only off-peak in USD: ``off_peak_usd``
    conditional_charges: List[str]  # Positive opt-in/media meters on an OpenRouter text tariff (e.g. image, web_search)


class ModelCatalogApiSource(TypedDict):
    """A configured API connection, including when it returned no models. Its transport is not model or key eligibility."""

    id: str
    label: str
    processing_transport: NotRequired[List[Literal["standard", "fast", "economy", "ultrafast"]]]


# `view=sources` answers its descriptors with empty `items`; `source_id` takes an optional
# `credential_profile_id`.
class ModelCatalogResponse(TypedDict, total=False):
    """Subscription declarations (``view=sources``), raw models (``source_id``), a native agent inventory
    (``harness_id``) or one API/local connection (``provider_id``). A whole read keeps completed results and
    named errors at its 20-second deadline. ``account_catalogs`` retain per-account evidence;
    ``partial`` marks an incomplete view; ``store_id`` names the store from the engine handshake."""

    items: Required[List[ModelCatalogItem]]
    errors: Required[List[Dict[str, Any]]]  # {provider_id, error, stage?, duration_ms?, source_id?, code?, ...}
    model_sources: Required[List[Dict[str, Any]]]
    api_sources: List[ModelCatalogApiSource]
    account_catalogs: List[Dict[str, Any]]
    session_catalog: Dict[str, Any]  # Native harness row; distinct from subscription model transports.
    partial: bool
    store_id: str


class ModelProcessingEndpoint(TypedDict):
    """One endpoint of an OpenRouter model: ``service_tier`` (null=Standard, ``flex``, ``priority``, ``ultrafast``),
    ``mode`` (host tier), ``price`` (USD per 1M text tokens), ``conditional_charges`` (positive opt-in/media meters)."""

    tag: str
    service_tier: NotRequired[Optional[str]]
    mode: NotRequired[Literal["standard", "fast", "economy", "ultrafast"]]
    price: NotRequired[ModelPrice]
    conditional_charges: NotRequired[List[str]]


class ModelProcessing(TypedDict):
    """The tiers one model's endpoints list. ``complete``: every endpoint's tier was read for this route (a catalogue
    fact, never a price or the key's entitlement); nothing read is ``[]`` and false, never Standard-only."""

    modes: List[Literal["standard", "fast", "economy", "ultrafast"]]
    complete: bool
    endpoints: List[ModelProcessingEndpoint]


class ModelProcessingResponse(TypedDict):
    """``GET /api/model-catalog?processing_model=<route>``: one OpenRouter route's tiers, ``value`` as asked."""

    value: str
    processing: ModelProcessing


class OpenAICompatibleModelsRequest(TypedDict):
    """``POST /api/openai-compatible/models``: read the connection's model catalog once; nothing is saved."""

    baseUrl: str
    apiKey: NotRequired[str]
    connection: NotRequired[str]  # named compatible row; omitted = the built-in pair
    # which built-in pair a kept apiKey belongs to; omitted = the saved effective pair
    apiKeySetting: NotRequired[Literal["OPENAI_COMPATIBLE_API_KEY", "OPENAI_API_KEY"]]


class OpenAICompatibleModelsResponse(TypedDict):
    """``POST /api/openai-compatible/models``: upstream ``data[].id`` in upstream order, and the context window of each
    whose item states one."""

    models: List[str]
    windows: NotRequired[Dict[str, int]]
    error: NotRequired[str]


class McpListingAttempt(TypedDict):
    """The latest listing attempt, independent of any retained successful listing."""

    at: str
    ok: bool
    error: str
    partial: bool


class McpSignIn(TypedDict, total=False):
    """A remote server's sign-in (``mcp_oauth.status``), present once it asked for one."""

    state: Required[str]  # signed_in | sign_in_required
    reason: str  # not_signed_in | refresh_rejected | token_rejected | expired | insufficient_scope | signed_out ...
    since: Optional[str]
    issuer: str
    pending: bool  # a sign-in was begun and not completed
    required_scope: str  # with insufficient_scope: what a new sign-in asks for
    required_scope_since: Optional[str]  # with insufficient_scope: when that gap opened (None when an old record kept none); ISO timestamp, absent outside an open scope requirement.


class McpServerStatus(TypedDict, total=False):
    """One server identity. A rejected row reports its config error and zero tools."""

    id: Required[str]
    name: str
    enabled: Required[bool]
    configured_count: int  # MCP_ID_AMBIGUOUS groups all configured entries claiming this identity
    transport: str
    url: str  # credentials redacted
    auth_header: Any
    auth_configured: bool
    header_names: List[str]
    allowed_tools: List[str]
    cwd: str
    env_from_settings: Any
    configuration_warnings: List[str]
    schemas_at_start: bool  # the owner's pin: ask for call schemas from task start (Low/Max); grants and model limits apply
    task_session: bool  # stdio: one task loop's calls share one session (listings stay per call)
    browser_policy: bool  # that session's process may ask the host's browser policy per request
    skill: str  # owning skill name, or "" for a server configured directly
    skill_error: str  # why the skill-owned server is unavailable, or ""
    instructions: str  # the server's own usage text from initialize, untrusted
    map_tokens: int  # this server's part of the connections map (Main, Low/Max)
    schema_tokens: int  # all its call schemas, loaded or not
    tool_count: Required[int]
    tools: List[Dict[str, Any]]  # {name, prefixed_name, description}
    tool_name_collisions: List[Dict[str, Any]]
    last_error: Required[Optional[str]]
    last_refreshed: Any
    last_attempted: Any
    listed_at: Optional[str]
    latest_attempt: Optional[McpListingAttempt]
    complete: bool
    publication_error: str
    code: str
    sign_in: McpSignIn


class McpStatusResponse(TypedDict):
    """``GET /api/mcp/status``: configuration and the last listed tools; makes no network call."""

    enabled: bool
    sdk_available: bool
    sdk_error: Any
    tool_timeout_sec: Any
    servers: List[McpServerStatus]
    weights: Dict[str, int]  # {tools, map_tokens, schema_tokens_from_task_start}: catalog potential


class McpRefreshRequest(TypedDict, total=False):
    """``POST /api/mcp/refresh``: one server, or every server without ``server_id``. Safe to repeat."""

    server_id: str


class McpRefreshResponse(TypedDict, total=False):
    """One server: ``{server_id, ok, tool_count, ...}``, failure ``{server_id, ok: false, error,
    code?, not_started?}``. Every server: ``{refreshed: {server_id: one-server answer}}``, plus
    ``error`` when MCP is disabled."""

    server_id: str
    ok: bool
    published: bool
    publication_error: str
    tool_count: int
    configuration_warnings: List[str]
    tool_name_collisions: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]
    error: str
    code: str
    not_started: bool
    refreshed: Dict[str, Any]


class McpSignInRequest(TypedDict, total=False):
    """``POST /api/mcp/sign-in``: ``begin`` (answers the provider page to open), ``complete`` (the provider's
    return: ``state`` with ``code`` or ``error``, or the address the browser stopped on as ``returned_url``) or
    ``sign_out``. ``client_id``/``client_secret``: the owner's own registration where a provider has no other."""

    action: Required[str]
    server_id: str
    state: str
    code: str
    iss: str
    error: str
    error_description: str
    returned_url: str
    client_id: str
    client_secret: str


class McpSignInResponse(TypedDict, total=False):
    """``ok: false`` carries ``code`` (``MCP_AUTH_REQUIRED`` with its ``reason``, or ``MCP_UNAVAILABLE`` with reason
    ``not_sent``: stopped here before anything changed at the provider, its technical ``detail`` apart) and ``error``."""

    ok: Required[bool]
    server: str
    url: str
    redirect_uri: str
    scope: str
    revoked: Optional[bool]
    listing: Dict[str, Any]
    code: str
    reason: str
    error: str
    detail: str


class McpTestRequest(TypedDict, total=False):
    """``POST /api/mcp/test``: connect once and list tools; saves nothing. ``server`` is a draft
    server entry; with ``server_id`` its masked secrets are filled from that saved server."""

    server_id: str
    server: Dict[str, Any]


class McpTestResponse(TypedDict, total=False):
    """A failed test is 200 with ``ok: false``."""

    ok: Required[bool]
    server_id: str
    tool_count: int
    configuration_warnings: List[str]
    pagination_truncated: bool
    tools: List[Dict[str, Any]]  # {name, description}
    code: str
    error: str


# --- Updates and core control ------------------------------------------------------------------

class UpdateProgress(TypedDict, total=False):
    """The last admitted apply attempt, kept across restarts; ``{}`` when there is none, a named ``unknown``
    when it cannot be read. An observation, never authority. ``active`` is true only while THIS server
    executes it. ``outcome`` stays empty until concluded: ``applied`` only after a later server's startup
    checks passed while serving the landed commit; ``not_applied``, ``rolled_back``, ``failed`` or
    ``unknown`` (``reason`` names the missing evidence; a boot ``failed`` names ``rollback_incomplete``).
    ``work_stop`` appears only on the executor's own conclusion; ``none`` means it reached no worker or
    service teardown. A version, SHA or reconnect alone proves nothing."""

    operation_id: str
    generation: str
    current_generation: bool
    stage: str
    started_at: str
    stage_started_at: str
    active: bool
    result: str
    error: str
    restart_required: bool
    outcome: Literal["", "applied", "not_applied", "rolled_back", "failed", "unknown"]
    outcome_at: str
    concluded_by: Literal["executor", "boot"]
    reason: str
    blockers: List[str]
    work_stop: Literal["", "none", "invoked"]
    base_sha: str
    target_sha: str
    tx_attempt_id: str
    keep_branch: str
    stash_note: str

    retention_unconfirmed: bool  # live only: saving this observation failed, not the update itself
    generation_facts: Optional[Dict[str, Any]]  # Before/after observations, never an update verdict.


class UpdateLetter(TypedDict):  # outlives the update it describes; relation lets the panel relabel it without deleting
    """The update description, written by Ouroboros as ordinary work and never by a check.
    ``relation``: pending, applied, superseded, other, or '' without text. ``state`` none: nothing
    saved yet (still projected for a checked range, retained material or the owner's request)."""

    state: str  # ready | failed (old records only) | none
    relation: str  # pending: offered now; applied: in the running source; superseded: same base, different target (not ancestry); other: source moved
    text: str  # markdown; empty when nothing is saved.
    author_version: str  # the Ouroboros version that wrote it.
    target_version: str  # the version it describes.
    written_at: str  # ISO 8601.
    error_kind: str  # a retained old failure, or the last check's `material_unavailable`/`runtime_source_unavailable`.
    error_text: str  # short, secret-free.
    key: Dict[str, Any]  # {base_sha, target_sha, update_channel, target_ref}; the exact range the text describes ({} without text).
    has_last_good: bool  # `text` is an old previous good letter kept through a failed rewrite; `relation`, `key` and the provenance describe THAT letter.
    description_current: bool  # the shown text covers exactly the running-source to checked-target range; a newer post-merge run never clears it.
    target_in_offer: bool  # a superseded text's target lies inside that checked range, by recorded whole-range membership or first-parent qualification.
    failed_at: str  # ISO 8601 of the retained failure or the check's material error.
    latest_failed_key: Optional[Dict[str, Any]]  # that failure's range, never the provenance of retained text.
    # Exact-range receipts and observed CI, with gaps. ``landed_over_review`` lists this install's recorded
    # FAIL/no-verdict landings in the range ({sha, subject, reason, outcome}); [] means none, absent is unknown.
    qualification: NotRequired[Optional[Dict[str, Any]]]  # Only ``qualification_summary`` reduces that list to a count.
    revision: int  # compared by every writer; 0 before the first save.
    author: Dict[str, Any]  # {task_id, model, requested} — host-derived
    checked_key: Optional[Dict[str, Any]]  # the last offer whose check facts were recorded.
    material: Optional[Dict[str, Any]]  # {key, collected_at, text_bytes (the max_bytes reading the whole text), commits, bodies_read, bodies_omitted}
    request: Optional[Dict[str, Any]]  # {task_id, current_task_id, mode, key, requested_at, revision_at_request (save CAS),
    #                                    replaces_revision? (proven partial text), saved, status, execution_observation: unknown, stop_state: held/pausing/unknown, cancel_state: pending}


class UpdateTransactionState(TypedDict, total=False):
    """Inactive: `active=false`; a live transaction names its phase and resolver task when known (CLIENT_CONTRACT §15).
    `attempt_id` binds `tx_attempt_id`; unknown `pre_restart_smoke` is omitted and does not authorize Restart."""

    active: Required[bool]
    phase: str
    task_id: str
    attempt_id: str
    restart_required: bool
    local_work_recovery: bool
    assisted_recovery_held: bool  # Recovery could not verify this transaction's continuation.
    pre_restart_smoke: Literal["pending", "passed"]


class UpdateStatusResponse(TypedDict, total=False):
    """``GET /api/update/status`` (no network) and ``POST /api/update/check`` (fetches first, records range
    facts but never prose, and broadcasts ``update_progress_changed``). ``running_sha`` is the commit the
    running core started from; ``current_sha`` is the checkout's. Passive ``check_ok`` is null, or false
    without an offer on ``git_checkout_unverified``. ``ahead``/``behind`` count commits (history);
    ``local_changes`` describes the checkout's content, omitted without comparison: ``present`` is a tree delta since
    the shared base, not authorship or upstream equivalence, and never replaces the apply merge plan."""

    running_sha: Required[str]
    current_version: str
    latest_version: str
    official_tags: List[Dict[str, Any]]  # observed on a successful check: {tag, sha, source}; absent if unread
    update_tx: Required[UpdateTransactionState]
    update_progress: Required[UpdateProgress]
    letter: Optional[UpdateLetter]
    letter_unavailable: bool  # projection failed; a null letter alone is an observed absence; the other update facts stay usable
    boot_deferred: bool  # only true: this serving generation's boot left Update undecided (e.g. store unpublished, smoke unable to run); its transaction stays
    boot_waiting: str  # saved_queue blocks a landed update check; assisted_provider / assisted_dispatch block resolver recovery
    after_update: Optional[Dict[str, Any]]  # Retained before/after process samples; missing observations stay null.
    managed: bool
    remote: str
    remote_branch: str
    target_ref: str
    official_repo_url: str
    update_channel: str
    current_branch: str
    current_sha: str
    current_short_sha: str
    latest_sha: str
    latest_short_sha: str
    latest_message: str
    ahead: int
    behind: int
    local_changes: Literal["absent", "present", "unknown"]
    local_changes_base: str
    local_changes_reason: Literal["unresolved_sha", "shallow_history", "git_error", "several_bases", "no_shared_base"]
    dirty: bool
    dirty_count: int
    dirty_preview: List[str]
    warnings: List[str]
    check_ok: Optional[bool]
    check_saved: bool  # only false: this fetching check's Git result stands, but it was not saved
    available: bool
    safe_to_apply: bool
    checked_at: str
    checked_target_sha: str
    from_cache: bool
    managed_by_deployment: str  # its administrator replaces the serving program: why in-app updates refuse


class CommandRequest(TypedDict):
    """``POST /api/command``: a slash command (``/restart``, ``/panic``, ``/review``, ``/evolve``,
    ``/bg``, ``/status``) or any other text, which becomes an owner message in Main (a program that is not the
    owner sends ``AgentNoteRequest`` instead; a body with neither is a 400). ``visible_text``
    adds a system row; the same ``visible_task_id`` within 5 seconds is answered as deduped.
    ``ui_control`` (``{name, owner_text?}``) says a host-drawn control composed ``cmd``: no owner
    message is written for it, only ``owner_text`` (words typed into the control) is theirs; malformed: 400."""

    cmd: str
    reply_to: NotRequired[str]
    reply_excerpt: NotRequired[ReplyExcerpt]
    if_boot: NotRequired[str]  # optional boot.since precondition, before queueing; Panic ignores it
    client_surface: NotRequired[Dict[str, Any]]
    visible_text: NotRequired[str]
    visible_task_id: NotRequired[str]
    task_constraint: NotRequired[Dict[str, Any]]
    ui_control: NotRequired[Dict[str, Any]]


class AgentNoteAuthor(TypedDict):
    """The author an agent's note declares: exactly these two keys (a basis or identity field is refused)."""

    kind: Literal["agent"]
    label: str  # 1-120 characters after control and line-break characters become spaces; shown as declared


class AgentNoteRequest(TypedDict):
    """An agent's literal note for a room (#3873), not owner input; Main without a target. Other keys are a 400 before
    any note effect. The real Panic command takes its emergency path before note handling; it is not part of this
    request shape. At most one target: ``project_id`` or a Project's ``chat_id`` (404 unknown, 409 closed: never Main
    instead) or ``workspace_path`` (its folder's open Project, the closest ancestor, else Main)."""

    text: str
    author: AgentNoteAuthor
    reply_to: NotRequired[str]  # a citation, as a command's: never steering
    reply_excerpt: NotRequired[ReplyExcerpt]
    if_boot: NotRequired[str]
    project_id: NotRequired[str]
    chat_id: NotRequired[int]  # 1 is Main
    workspace_path: NotRequired[str]  # absolute
    idempotency_key: NotRequired[str]  # [A-Za-z0-9_.:@+-]{1,128}: the same note rejoins its row, another is a 409
    origin: NotRequired[Dict[str, str]]  # the note's own return address, data on its row, never authority: program,
    # session_id, session_title, workspace_path, correlation_id, hop (one or two digits)


class AgentNoteResponse(TypedDict):
    """A note's receipt: the author the host recorded (``basis`` is the host's), the saved row and ``delivery``:
    ``queued`` once the saved row was handed to the queue, ``unconfirmed`` for a rejoined row whose handoff a crash
    cut short: saved, and nothing queues it again. An answer without these fields is an older host's."""

    status: Literal["ok"]
    accepted: Literal[True]
    author: Dict[str, Any]  # history's ``DeclaredAuthor``
    row_address: str
    delivery: Literal["queued", "unconfirmed"]
    chat_id: NotRequired[int]  # the room it landed in
    project_id: NotRequired[Optional[str]]
    routing: NotRequired[Dict[str, Any]]  # resolved: explicit_project, explicit_chat, workspace_exact, workspace_ancestor,
    # main_default, main_no_match, main_ambiguous (with candidates: project_id, name, chat_id, working_dir) or rejoined
    deduped: NotRequired[bool]  # an idempotency_key that rejoined its earlier row


class CommandResponse(TypedDict, total=False):
    """``{status: "ok"}``: queued, except Panic: ``{status: "ok", persisted: true}``, latched and saved for the next
    start; an older core's bare ``{status: "ok"}`` answered Panic before its save. ``{ok, deduped, task_id}`` for a
    deduped repeat."""

    status: str
    persisted: bool  # Panic only, always true: its stop is saved (#5015)
    ok: bool
    deduped: bool
    task_id: str


class CommandRefusal(TypedDict):
    """``POST /api/command`` 400/404/409/503: ``accepted: false`` is present only when the door refused before queueing
    (an invalid ``reply_to`` or ``if_boot``, a changed boot, no queue yet, a note's room or key): nothing was queued.
    Without it the outcome stays unknown: an error raised after enqueue does not undo the command."""

    error: str
    accepted: NotRequired[bool]  # always false when present
    reason_code: NotRequired[str]  # boot_changed; a note's project_not_found, project_closed and the like (§15)


class GitRollbackRequest(TypedDict):
    target: str  # a commit or tag
    label: NotRequired[str]  # what the person chose (a release name), naming the switch while ``target`` is executed


class GitRollbackResponse(TypedDict):
    """Running work is interrupted and the core restarts; confirm ``running_sha`` afterwards."""

    status: str  # ok | restart_required
    message: str
    restarting: bool
    switch_deferred: bool


class GitPromoteResponse(TypedDict):
    """``POST /api/git/promote``: move the local stable branch to the current commit (no push)."""

    status: str
    sha: str
    message: str


class ResetRequest(TypedDict):
    """The owner's explicitly versioned ``POST /api/reset/v1`` confirmation. Any other body or the legacy path is
    refused (400 ``reset_confirmation_required``) and records nothing. R8/R9 have no such route and refuse this
    token; a legacy bodyless POST performs no Reset here either."""

    confirm: str  # "reset_all_data:v1"


class ResetResponse(TypedDict):
    """POST acknowledges the request for a restart, never a deletion, and names the Reset it accepted
    (``reset_id``). GET reports ``none``, ``requested``, ``complete``, ``interrupted`` or ``unknown``: ``requested``,
    ``complete`` and ``interrupted`` carry that Reset's ``reset_id``, while ``none`` and ``unknown`` name none. A
    complete read names what was removed, any kept open logs and where the previous profile's Project notes were set
    aside, relative to the data root and as a path on this computer: both ``None`` when no Project had notes to keep.
    An interrupted read carries its ``error``, ``deleted`` once something was removed, and the pair only while that
    folder holds notes: a move that fails is undone and names none."""

    status: str
    reset_id: NotRequired[str]
    deleted: NotRequired[List[str]]
    retained_logs: NotRequired[List[str]]
    projects_set_aside: NotRequired[Optional[str]]
    projects_set_aside_path: NotRequired[Optional[str]]
    restarting: NotRequired[bool]
    error: NotRequired[str]


class _ProjectCostTotals(TypedDict):
    """Day or span spend, aggregated before rounding; null means no settled price was recorded."""

    settled_usd: Optional[float]  # the known parts (estimated and partial included); null when none has a price.
    confirmed_usd: Optional[float]  # the confirmed part of settled_usd.
    estimated_usd: Optional[float]  # the estimated part of settled_usd.
    price_basis: Literal["confirmed", "estimated", "mixed", "unknown"]  # presence, not the amount's magnitude
    unknown_unmetered: int  # records without a full price.
    non_final_rows: int
    accounting_open_rows: int  # the ledger's open accounting: the two counts below and settled estimates
    open_rows: int  # calls with no recorded outcome (reserved, dispatched)
    unresolved_rows: int  # calls ended unreconciled (an answer may have arrived) or with an unknown outcome
    physical_calls: int
    subscription_sessions: int


class ProjectDayCost(_ProjectCostTotals):
    day: str  # YYYY-MM-DD, UTC.


# One room's spend by UTC calendar day over [`since`, `until`) (ISO UTC: the oldest day's midnight to
# the request), records with a known date only: `selector` is `project:<id>` (closed projects too),
# `main` or `unassigned` (records outside Main and the projects: other rooms such as places, or none
# known; a deleted project's records stay its own, never Main's or these); `rows` are the days with
# records, newest first, `[]` when there are none. A null amount is unknown, never zero; 0 is a measured
# zero.
class ProjectDaysView(TypedDict):
    available: Literal[True]
    selector: str
    days: Literal[7, 30]
    timezone: Literal["UTC"]
    since: str
    until: str
    rows: List[ProjectDayCost]
    total: _ProjectCostTotals  # the whole span, aggregated before rounding.
    integrity_degraded: bool  # ledger-wide: earlier journal rows were quarantined, so sums or this slice may be incomplete.


class ProjectDaysUnavailable(TypedDict):  # A view refused: selector or span unknown, or the ledger or room assignments cannot be read.
    available: Literal[False]
    selector: str
    error_code: Literal["unknown_selector", "unknown_days", "ledger_unavailable", "project_source_unavailable"]


class CostBreakdownResponse(TypedDict, total=False):
    """``GET /api/cost-breakdown``: spend from the physical-attempt ledger. Table rows (``by_model``,
    ``by_api_key``, ``by_model_category``, ``by_task_category``) are ``{cost, calls, unknown_unmetered,
    non_final_rows, cost_final, ...tokens}``; ``cost_final`` false means rows are still open. A 503 is
    ``CostBreakdownUnavailableResponse``."""

    total_cost: float
    total_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    total_cache_write_tokens: int
    prompt_cache_ttls: Dict[str, Any]
    by_model: Dict[str, Any]
    by_api_key: Dict[str, Any]
    by_model_category: Dict[str, Any]
    by_task_category: Dict[str, Any]
    accounting: Required[Dict[str, Any]]
    unattributed: Dict[str, Any]
    # ``?period=24h|7d|30d`` only. See CLIENT_CONTRACT, Spend for units and pricing; cost_period.py builds:
    # {available, period, since, until, tariff_observed_at, cache_writes: [...],
    #  uncached_input: [{class, detail, calls, uncached_tokens, prompt_tokens, priced_calls, cost}],
    #  account_credits: [{harness, profile, payer, admissions}],  # selections, not charges
    #  models: [{model, calls, cost, priced_rows, open_rows, unpriced_rows, unshared_cost, unshared_calls,
    #    uncounted_calls, uncounted_input_tokens, tokens, tokens_shared, by_class, write_price_in_reads, write_price_lifetime,
    #    by_upstream?: [{provider, calls, cost, prompt_tokens, cached_tokens, completion_tokens, effective_usd_per_m, cache_hit_rate}]}]}
    # Unavailable: {available: false, period, error_code} plus periods for unknown_period.
    period: Dict[str, Any]
    project_days: Union[ProjectDaysView, ProjectDaysUnavailable]  # ``?project_days=<selector>&days=7|30`` only
    route_preferences: List[Dict[str, Any]]  # saved per-route provider preferences (even on zero-spend/offline routes)


class CostProjectDaysResponse(TypedDict):
    """``GET /api/cost-breakdown?view=project_days``: the room view alone, without reading the page's totals;
    its refusal answers 200 as in the combined response."""

    project_days: Union[ProjectDaysView, ProjectDaysUnavailable]


class CostAccountingUnavailable(TypedDict):
    available: Literal[False]
    authority: Literal["physical_attempt_ledger"]
    cost_final: Literal[False]
    error_code: Literal["ledger_unavailable"]


class CostBreakdownUnavailableResponse(TypedDict):
    """``GET /api/cost-breakdown`` 503: the ledger cannot be read, so spend is unknown, never zero; a requested
    room view is refused with its own selector (``ledger_unavailable``), never dropped."""

    error: str  # "Physical-attempt accounting unavailable"
    accounting: CostAccountingUnavailable
    route_preferences: NotRequired[List[Dict[str, Any]]]
    project_days: NotRequired[ProjectDaysUnavailable]


class RouteObservationResponse(TypedDict, total=False):
    """``GET /api/route-observation``: bounded cross-lane route awareness snapshot (same backend as ``inspect_route``)."""

    ok: Required[bool]
    inspected_at: str
    target: Dict[str, Any]
    controls: Dict[str, Any]
    catalog_claims: Dict[str, Any]
    empirical: Dict[str, Any]
    configured: Dict[str, Any]
    start: Dict[str, Any]
    measurements: Dict[str, Any]


class RoutePreferencesClearResponse(TypedDict):
    """``DELETE /api/route-preferences``: clears Ouroboros's saved per-route serving preferences without touching Settings."""

    ok: bool
    cleared: bool
    route: str
    route_preferences: List[Dict[str, Any]]
    note: str


__all__ = [
    "ExtensionHealthChangedOutbound",
    "SkillMcpServerFact", "InstalledSkill", "ExtensionsIndexResponse", "ExtensionManifestResponse", "ExtensionSettingsSectionResponse",
    "SkillToggleRequest", "SkillRevisionRequest", "SkillReviewRequest", "SkillGrantRequest", "SkillDeleteRequest",
    "SkillToggleResponse", "SkillActionRefusal", "SkillDaemonsResponse", "SkillLifecycleJob",
    "SkillLifecycleQueueResponse",
    "SkillReviewResponse", "SkillReviewHistoryDetailResponse", "SkillReconcileResponse",
    "MarketplaceSkillSummary", "MarketplaceInstalledSkill", "ClawHubPreviewResponse",
    "MarketplaceInstallRequest", "MarketplaceUpdateRequest", "MarketplaceInstallResponse",
    "MarketplaceUninstallResponse", "MarketplaceSearchResponse", "MarketplaceInstalledResponse",
    "HubPublicationClearRequest", "HubPublicationClearResponse",
    "ClaudexorProblem", "ClaudexorMaintenanceProblem", "ClaudexorAccountTarget",
    "ClaudexorLoginJobProblem",
    "ClaudexorRestartRun", "ClaudexorRestartRuns", "ClaudexorRestartWarning", "ClaudexorRestartPreview",
    "ClaudexorRestartRequest", "ClaudexorRestartReceipt", "ClaudexorRestartResponse", "ClaudexorRestartProblem",
    "ClaudexorMaintenanceRequest", "ClaudexorMaintenanceOperation", "ClaudexorMaintenanceInventory",
    "ClaudexorQuotaRefreshRequest", "ClaudexorRefreshAttempt", "ClaudexorAccountResources", "ClaudexorAccountResetRequest",
    "ClaudexorAccountResetReceipt", "ClaudexorLoginRequest", "ClaudexorLoginInputRequest",
    "ClaudexorProfileEnabledResponse", "ReviewPoolResponse",
    "ModelPriceTier", "ModelPrice",
    "ModelCatalogItem", "ModelCatalogApiSource", "ModelCatalogResponse", "ModelProcessingEndpoint", "ModelProcessing",
    "ModelProcessingResponse", "OpenAICompatibleModelsRequest", "OpenAICompatibleModelsResponse",
    "McpListingAttempt", "McpSignIn", "McpServerStatus", "McpStatusResponse",
    "McpRefreshRequest", "McpRefreshResponse", "McpSignInRequest", "McpSignInResponse", "McpTestRequest",
    "McpTestResponse",
    "UpdateProgress", "UpdateLetter", "UpdateTransactionState", "UpdateStatusResponse",
    "CommandRequest", "AgentNoteAuthor", "AgentNoteRequest", "AgentNoteResponse", "CommandResponse", "CommandRefusal",
    "GitRollbackRequest", "GitRollbackResponse", "GitPromoteResponse",
    "ResetRequest", "ResetResponse", "CostBreakdownResponse", "CostAccountingUnavailable", "CostBreakdownUnavailableResponse",
    "CostProjectDaysResponse", "ProjectDayCost", "ProjectDaysView", "ProjectDaysUnavailable",
    "RouteObservationResponse", "RoutePreferencesClearResponse",
]
