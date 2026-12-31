"""Describes what a separate client needs beside the chat, such as setup and files.

These TypedDicts describe the generation's interface (``StateResponse.served_ui``) and its public
configuration (``GET /api/ui/config``), read-only setup
(``GET /api/onboarding/bootstrap`` mirrors ``setup_bootstrap``), the settings writers' durable-outcome refusal, the
auth gate's JSON login, the derived ABI document ``GET /api/contract`` publishes, and the
bodies of the everyday journey routes (projects, files, places, owner controls, schedules) whose
handlers check their fields by hand.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from ouroboros.delegate_custody_usage import CostCustody
from ouroboros.cost_projection import CostPresentation
from ouroboros.gateway.model_route_contracts import WebSearchSource
from ouroboros.gateway.peer_contracts import PeerLinkView
from ouroboros.gateway.reference_contracts import HostNotice
from ouroboros.gateway.work_contracts import (  # the owner's model and tier choices live with the routes they name
    ChatModelChoice, ChatModelRoute, MainBindingConditions, MainChatChoice, OwnerChatModelRequest, OwnerChatModelResponse,
    OwnerChatProcessingRequest, OwnerChatProcessingResponse, ProcessingTier,
    RecipientChecker, RecipientConfirmation, RecipientEngine, RecipientRoute, RecipientsPreview,  # server engines
)

try:  # Python 3.11+
    from typing import Literal, NotRequired, Required, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import Literal, NotRequired, Required, TypedDict  # type: ignore[assignment]


class ServedUiState(TypedDict):
    """The main interface THIS server generation serves at ``/`` and ``/static``: the applied
    selection (fixed until the core restarts), not the requested value and not an asset digest.
    A directory that could not be applied serves the builtin interface and says why."""

    source: Literal["builtin", "directory", "none"]
    error: NotRequired[str]
    # Builtin only: first 8 characters of the commit its files come from, "" when unknown; absent on older cores.
    revision: NotRequired[str]


class UiPublicConfigResponse(TypedDict):
    """``GET /api/ui/config``: a JSON object of strings with no defined keys, ``dict[str, str]``, ``{}`` when
    nothing is set. Each key is the name of an ``OUROBOROS_UI_PUBLIC_<NAME>`` launch variable after that exact
    prefix, removed once; its case is the host's (POSIX keeps it, on Windows names arrive upper-cased) and the
    bare prefix names nothing. Each value is the variable's string as given, empty included. The core reads them
    once per server generation, whatever ``OUROBOROS_UI_DIR`` selects, and every user of the interface reads them.
    The core does not filter or redact these public values, so operators must never publish a secret this way."""


class SetupStep(TypedDict):
    id: str
    title: str
    railTitle: str  # the step's short name in the rail; ``title`` heads the step itself
    railCopy: str
    copy: str
    footer: str


class OnboardingProgramFailure(TypedDict):
    """A verified subscription whose agent models cannot fill a required seat."""

    harness: str
    reason: Literal["empty", "unreadable", "incompatible"]
    detail: str


class OnboardingSubagentsPreviewResponse(TypedDict):
    """Read-only canonical actor draft returned to Settings/onboarding."""

    ok: bool
    model_settings: Dict[str, Any]  # its proposals; the roster and the limits are made with them applied
    available_subagents: Dict[str, Any]
    computers: NotRequired[Dict[str, Any]]  # comparison only: {new_sessions: str, agents: {subagent_id: str}}
    processing_preference: NotRequired[str]  # always empty since the global tier retired
    assignments_if_unchanged: NotRequired[Dict[str, str]]  # only where this preview read the saved roster itself
    known_spend_gaps: List[str]  # what the draft's limits cannot count, as GET /api/settings names it after a save
    partly_counted_spend: List[Dict[str, str]]  # what they count only under a price condition, the same way: {name, condition}, as SettingsMeta
    source: str
    diagnostics: list[Dict[str, Any]]


class SetupProviderField(TypedDict):
    """One credential, endpoint or consent input; ``settingKey`` is the settings key it saves into."""

    id: str
    stateKey: str
    settingKey: str
    settingsInputId: str
    label: str
    placeholder: str
    note: str
    inputType: str
    group: Literal["primary", "more"]


class SetupKimiEffortProfile(TypedDict):
    """One Kimi profile's documented model IDs; an unlisted ID takes ``default``."""

    adjustable: List[str]
    fixed: List[str]
    default: Literal["adjustable", "generic"]


class SetupKimiEffort(TypedDict):
    """``kimi_code.effort_contract``: the local tier each Kimi level comes from, per Kimi profile."""

    tiers: Dict[str, Literal["low", "high", "max"]]
    profiles: Dict[str, SetupKimiEffortProfile]


class SetupProviderProfile(TypedDict):
    label: str
    providerCopy: str
    modelCopy: str
    kimiEffort: NotRequired[SetupKimiEffort]  # on ``openai-compatible`` only


class SetupModelSlot(TypedDict):
    slot: str
    stateKey: str
    settingKey: str
    inputId: str
    label: str
    note: str
    settingsInputId: str
    settingsToggleId: str
    managed: bool  # a deployment policy fixes it: shown, never edited or written


class SetupModeChoice(TypedDict):
    """A ``runtimeModes`` row; ``value`` is what the setting stores."""

    value: str
    label: str
    tone: str
    className: str
    copy: str


class SetupLocalRoutingMode(TypedDict):
    value: str
    buttonLabel: str
    label: str
    flags: List[bool]  # USE_LOCAL_MAIN, USE_LOCAL_LIGHT, USE_LOCAL_CONSCIOUSNESS, USE_LOCAL_FALLBACK


class SetupBudgetField(TypedDict):
    stateKey: str
    settingKey: str
    inputId: str
    title: str
    label: str
    note: str
    default: float
    min: str
    step: str


class SetupSubscriptionField(TypedDict):
    """A wizard declaration (not a setting) sent with ``POST /api/onboarding/complete``."""

    id: str
    payloadKey: str
    label: str
    note: str


class SetupContract(TypedDict):
    scopedModelCatalogs: NotRequired[bool]
    nativeSessionAccountScope: NotRequired[Literal["work", "owned"]]
    version: int
    hostMode: Literal["web", "desktop"]
    steps: List[SetupStep]
    providerFields: List[SetupProviderField]
    providerProfiles: Dict[str, SetupProviderProfile]
    modelSlots: List[SetupModelSlot]
    runtimeModes: List[SetupModeChoice]
    localRoutingModes: List[SetupLocalRoutingMode]
    budgetFields: List[SetupBudgetField]
    subscriptionFields: List[SetupSubscriptionField]


class SetupLocalPreset(TypedDict):
    label: str
    source: str
    filename: str
    contextLength: int
    chatFormat: str
    fileGb: float  # the download
    memoryGb: Optional[float]  # held by a running server as measured at memoryContextLength; null: not measured
    memoryContextLength: Optional[int]


class RetainedTier(TypedDict):
    """A retired global tier the saved settings still keep (``config.retained_tier_fact``): a role without a tier of its
    own takes ``tier`` where it serves itself, after the ``launch`` role map; Main always."""

    tier: str
    launch: Dict[str, Any]
    chosen: NotRequired[list[str]]  # entries edited individually, including a saved Default


class SettingsNetworkMeta(TypedDict):
    bind_host: str
    bind_port: int
    lan_ip: str
    reachability: Literal["loopback_only", "lan_reachable", "host_ip_unknown"]
    recommended_url: str
    warning: str


class SetupInitialState(TypedDict):
    """The wizard's starting values. Besides these keys it carries one key per
    ``contract.providerFields[].stateKey`` (a configured secret reads as ``secretPlaceholder``,
    never the secret), per ``contract.budgetFields[].stateKey`` and per ``contract.modelSlots[].stateKey``."""

    connections: List[Dict[str, Any]]  # masked OUROBOROS_CONNECTIONS rows, keyed by kind/name
    legacyCompatibleBaseUrl: str  # saved OPENAI_BASE_URL, display only: completion never writes it
    ownAddressKinds: List[str]  # kinds whose built-in key goes to this install's own address: not tried unasked
    safetyModel: str
    providerProfile: str
    runtimeMode: str
    skillsRepoPath: str
    localPreset: str
    localSource: str
    localFilename: str
    localPort: int
    localContextLength: int
    localGpuLayers: int
    localChatFormat: str
    localRoutingMode: str
    modelAccounts: Dict[str, Any]
    modelContextWindows: Dict[str, Any]
    modelProcessingPreferences: Dict[str, Any]  # Role tiers; only `.main` may also be `ultrafast`.
    retainedTier: NotRequired[RetainedTier]  # the old tier the map above holds as filled on the saved routes
    role_tiers_if_unchanged: NotRequired[str]  # the web bootstrap's token of that map: sent back with the draft
    connections_if_unchanged: NotRequired[str]  # the Settings read token of the named connection list
    automaticModels: List[str]  # model-slot stateKeys neither the document nor an operator's variable sets
    localFallbackOnly: bool  # fallbackModel is the local-only choice's label: name it in propose_models while unedited
    launchBackedConnections: List[str]  # ids of shown named keys the launch OUROBOROS_CONNECTIONS supplies: Turn off only


class SetupConsciousnessOffer(TypedDict):
    """``setup_bootstrap.consciousness_offer``: the setup's Consciousness switch (its words: ``first_run_words``)."""

    offered: bool  # the next boot mints a first state and setup never completed here; else no switch
    enabled: Optional[bool]  # the control as a state shows it; null where offered (the switch starts on) or unknown
    autonomy: Literal["observe", "act", "full"]
    dailyUsd: float  # rolling-24h recorded-spend allowance; subscription quota is separate. The Limits step's number starts here; moved, it is sent as OUROBOROS_CONSCIOUSNESS_DAILY_USD, zero included
    maxTasks: int  # how many of its own tasks may run at once; 0 = it starts none
    words: Dict[str, str]  # gloss, off, on, lead, offAway, onAway, subscriptionCost, door, summaryLead (meaning, choice: older pages)


class SetupSpendingLimit(TypedDict):
    """``setup_bootstrap.spending_limit``: the one limit that rules here, for the setup's Limits step."""

    settingKey: str  # the sum goes to Preview and Start under this key
    period: Literal["month", "total"]
    value: Optional[float]  # null: no limit rules
    default: float
    min: str
    step: str
    zone: str  # the zone a ruling month turns in; empty before a month is saved, which takes the saving page's
    sendUntouched: bool  # a new install: send ``value`` even unedited; elsewhere only an edit is sent


class SetupBootstrap(TypedDict):
    """``setup_bootstrap.build_setup_bootstrap``: what the builtin wizard page embeds."""

    hostMode: Literal["web", "desktop"]
    freshInstall: bool  # display provenance only; completion re-proves install eligibility
    supportsLocalRuntimeControls: bool
    stepOrder: List[str]
    modelDefaults: Dict[str, Dict[str, str]]  # provider profile -> slot -> model id
    localPresets: Dict[str, SetupLocalPreset]
    modelSuggestions: List[str]
    secretPlaceholder: str  # a prefilled credential that is configured holds this marker
    contract: SetupContract
    initialState: SetupInitialState
    consciousnessOffer: SetupConsciousnessOffer  # display; the switch's position rides the completion request
    spendingLimit: SetupSpendingLimit
    deployment: Optional["SettingsDeploymentPolicy"]  # Settings' ``_meta.policy_state.deployment``; null unmanaged


class OnboardingBootstrapResponse(TypedDict):
    """``GET /api/onboarding/bootstrap``: a read that writes nothing. ``ready`` is the readiness
    ``GET /api/onboarding`` answers with 204; setup completes through ``POST /api/onboarding/complete``.
    A boot held for an interrupted Reset instead answers 409 ``reset_interrupted`` and serves no setup; so do settings
    that are there and cannot be read (409 ``settings_unreadable``)."""

    ready: bool
    bootstrap: SetupBootstrap


class FastBindIds(TypedDict):
    agents: Dict[str, str]  # current confirmations by subagent_id
    roles: Dict[str, str]  # current confirmations by role or zero-based fallback:N


class SettingsSaveRequest(TypedDict, total=False):
    """Open partial settings; control fields, including the owner's consent to send to an engine, are never stored.
    The fallback chain token binds the API connections already in the list. Send the displayed revision of
    a new Fast destination in ``if_unchanged.connection``.
    ``undo`` presents a change receipt's proof when Undo restores a stored value no new save may write."""
    if_unchanged: Dict[str, str]
    unset: List[str]
    recipient_confirmation: RecipientConfirmation
    undo: Dict[str, str]
    role_options: Literal["fallback", "websearch"]
    role_fast: str  # explicit Fast choice, e.g. fallback:1
    fast_bind_id: str  # 32 random lowercase hex digits to confirm an unchanged, saved Fast position
    fallback_from: List[int]  # old positions in the resulting order, -1 for additions
    agent_fast: str  # agent id on an explicit Fast choice, with roster and (for an API) connection read tokens
    agent_processing: str  # one explicit Standard, Economy or reset selection on the guarded roster
    websearch_confirmation_token: str  # the preview's token: the owner confirms who a skill's web search sends to
    processing_recovery_token: str  # a 409 offer's one-shot token, beside the same body: the owner confirms its message


class SettingsChange(TypedDict, total=False):
    """Sanitized commit facts. A secret has no token; a withheld value has no inverse; ``undo``, the proof of
    this change's inverse where its old value is one no new save may write."""
    old: Any
    new: Any
    old_absent: bool
    undo_unset: bool  # when present, Undo uses this instead of old_absent to decide whether to remove the key
    token: str
    undo: str
    withheld: Literal["secret", "structure"]


class SettingsReceipt(TypedDict, total=False):
    changes: Dict[str, SettingsChange]
    receipt: Literal["unavailable"]
    connection_edit: str  # the installed revision, only for a write conditioned on that connection's edit revision
    connection_revisions: Dict[str, Dict[Literal["old", "new"], str]]  # installed transitions from a confirmed Fast save


class SettingsTiming(TypedDict):
    effects: Dict[str, Literal["now", "next_call", "next_wake", "next_task", "next_task_engine", "restart", "local_model"]]
    tokens: Dict[str, str]


class SettingsRestartState(TypedDict, total=False):
    restart_required: bool
    restart_keys: List[str]
    restart_source_unknown_keys: List[str]
    unknown_keys: List[str]
    local_model: Dict[str, Any]
    summary: str
    running: Dict[str, Any]


class SettingsReadResponse(TypedDict, total=False):
    """``GET /api/settings``: effective settings (no custom key set to ``""``), secrets masked (password-class
    keys as the configured placeholder, others as a short prefix plus ``...``), and ``_meta``. Sending a
    masked value back means "unchanged"; ``""`` clears."""

    _meta: _contracts.SettingsMeta
    websearch_sources: List[WebSearchSource]  # skills Settings can offer as the web search Source, the saved one always


class _MainMemoryBudgetCounts(TypedDict, total=False):
    status: Literal["measured", "unavailable"]
    reason: str
    window_tokens: int
    frame_tokens: int
    installation_tokens: int
    work_reserve_tokens: int
    reply_reserve_tokens: int
    used_tokens: int
    available_tokens: int
    excess_tokens: int
    too_small: bool
    low_headroom: bool


class MainMemoryBudgetResponse(_MainMemoryBudgetCounts, total=False):
    """``GET /api/settings?main_memory_budget=1`` (§6.12): the read-only compact Main Nano budget.

    ``reference`` names the verified template/vocabulary family on success. The internal measurement of a
    pending edit adds ``pending`` only on exact in-process measurement; the Settings GET accepts no edits.
    If unavailable, ``reason`` names why (e.g. ``count_busy`` or ``settings_changed``). The page shows a figure
    only beside the same read's ``settings_tokens`` (its ``_meta.tokens``)."""

    model: str
    write_limited: bool
    scope: str
    settings_tokens: Dict[str, str]
    reference: str
    pending: _MainMemoryBudgetCounts


class SettingsPolicyAxis(TypedDict, total=False):
    """Configured/effective owner policy values shown by Settings."""

    configured: str
    effective: str
    current_process: str
    next_task: str
    source: Literal["saved", "environment", "default", "legacy", "deployment_policy", "unknown"]
    after_legacy_upgrade: str
    without_legacy_upgrade: str
    active_task_snapshot: bool
    restart_required: bool
    pending: bool
    applies: Literal["restart", "next_task"]


class SettingsPolicyState(TypedDict):
    """``_meta.policy_state`` of ``GET /api/settings``: configured versus effective Access and Supervisor
    (``gateway.settings._build_policy_state``), plus who else decides here: a managed deployment's policy, or the
    installer of a Python package."""

    access: SettingsPolicyAxis
    supervisor: SettingsPolicyAxis
    consciousness_supervisor: NotRequired[SettingsPolicyAxis]
    running_task_snapshot: bool
    deployment: NotRequired[SettingsDeploymentPolicy]  # absent outside a managed deployment
    packaged_installation: NotRequired[str]  # who updates an installed package, including an administrator if managed


class SettingsDeploymentChecker(TypedDict):
    """The organization's Safety Supervisor route; no connection value or secret."""

    model: str
    account: str
    fallbacks: List[str]
    connections: List[str]  # the connections its routes use, by picker id (``kind`` or ``kind@name``)
    fields: List[str]  # the flat settings its built-in routes read now (a compatible lane's pair included)
    local: bool  # a route answers from the local model server


class SettingsDeploymentRequirement(TypedDict):
    """One extension the policy requires: its pin and the custom settings it fixes, by name only; Settings and
    Skills add how the observing process sees it (``deployment_extensions.requirement_state``)."""

    name: str
    path: str
    content_hash: str
    settings: List[str]
    state: NotRequired[Literal["met", "unmet"]]
    reason: NotRequired[str]  # running, missing, collision, elsewhere, changed, review, grants, load_error, ...
    detail: NotRequired[str]  # the owner's sentence, with no fixed value in it
    observed_hash: NotRequired[str]  # the digest of other bytes found at the path
    process: NotRequired[Dict[str, Any]]  # role, pid, started (birth token) and observed_at of the observer


class SettingsDeploymentExtensions(TypedDict):
    """Required extensions and how ordinary work responds when one is not ready, including when it cannot read a
    fixed setting (``when_unmet`` is "" with no required extensions). With an execution domain, ``trusted`` lists
    the only packages ({name, path, content_hash}) whose code the service runs."""

    when_unmet: Literal["hold", "warn", ""]
    required: List[SettingsDeploymentRequirement]
    trusted: NotRequired[List[Dict[str, str]]]


class SettingsDeploymentPolicy(TypedDict):
    """What a managed deployment's policy file fixes (``deployment_policy.policy_state``)."""

    source: Literal["deployment_policy"]
    version: int
    digest: str  # the first 16 hex digits of the file's SHA-256, as this server generation read it
    access_max: Optional[str]
    min_coverage: Optional[str]
    checker: Optional[SettingsDeploymentChecker]
    allowed_exits: List[str]  # agent repeat, human release after DANGEROUS, human unchecked release
    organization_rules: bool
    extensions: Optional[SettingsDeploymentExtensions]


class SettingsWriteRefusal(TypedDict):
    """A settings-document writer's failure (Settings, onboarding, owner controls, language).
    ``saved`` is the durable fact: false = nothing was written; true = the bytes landed and a
    later step failed (``post_commit_failed``: retry that step, never re-save); null = unknown,
    the writer outlived the wait: re-read before deciding. An unknown outcome is no retry authority."""

    error: str
    saved: Optional[bool]
    code: NotRequired[str]
    reason_code: NotRequired[str]
    post_commit_failed: NotRequired[str]
    recipients: NotRequired[RecipientsPreview]  # 409 remote_recipient_unconfirmed / remote_recipient_preview
    message: NotRequired[str]  # 409 processing_recovery_confirmation_required: what to ask before repeating the save
    processing_recovery_token: NotRequired[str]  # beside that question, for this exact body once


class AuthLoginRequest(TypedDict):
    """``POST /auth/login`` as JSON (the gate also takes the form fields ``password``/``next``)."""

    password: str
    next: NotRequired[str]  # a same-origin path to return to; anything else becomes "/"


class AuthLoginResponse(TypedDict):
    """JSON login success; the session is the HttpOnly ``ouroboros_auth`` cookie set beside it."""

    ok: bool
    next: str


class ContractBody(TypedDict):
    """One request or response body: its media type and the ``schemas`` it may take (none: unpublished)."""

    content_type: str
    schemas: List[str]


class ContractHttpEntry(TypedDict):
    # ANY is the extension catch-all: GET/HEAD/POST/PUT/DELETE/PATCH, not OPTIONS.
    method: str
    path: str  # Starlette template: {name} is one segment, {name:path} the rest of the path
    path_params: List[str]
    auth: Literal["gate", "public", "asset_lease"]  # asset_lease: scoped read capability, never a session
    typed: bool  # False: the route is published without shapes (an explicit gap, not an empty schema)
    query: NotRequired[List[str]]
    headers: NotRequired[List[str]]  # request headers the handler reads; a trailing "!" marks a required one
    request: NotRequired[ContractBody]
    responses: NotRequired[Dict[str, ContractBody]]  # HTTP status, then 4xx/5xx for unlisted errors
    note: NotRequired[str]


class ContractWsEntry(TypedDict):
    type: str
    inbound: NotRequired[str]  # schema of the client -> server frame
    outbound: NotRequired[str]  # schema of the server -> client frame


class ContractWs(TypedDict):
    path: str
    messages: List[ContractWsEntry]
    extension_namespace: str


class GatewayContractResponse(TypedDict):
    """``GET /api/contract``: the gateway ABI derived from the router-verified endpoint index,
    the WS envelope index and the contract TypedDicts (``gateway/schema.py``). Unknown fields are
    additive; an older core without this route predates the published contract."""

    abi_version: str
    runtime_version: str
    core_paths: List[str]  # prefixes a same-origin proxy routes to the core
    interface_paths: List[str]  # the replaceable main interface ("/" and "/static")
    http: List[ContractHttpEntry]
    ws: ContractWs
    call_socket: NotRequired[Dict[str, Any]]  # separate PCM/media protocol, see CallSocketContract
    schemas: Dict[str, Dict[str, Any]]


# --- Journey bodies of routes whose handlers check fields by hand ---------------------------

class OwnerRuntimeModeRequest(TypedDict):
    """``POST /api/owner/runtime-mode``; the mode applies when the core next starts."""

    mode: Literal["light", "advanced", "pro", "cyber_pro"]


class OwnerContextModeRequest(TypedDict):  # `POST /api/owner/context-mode`.
    """Save the room's context for future actors; existing actors retain theirs."""

    mode: Literal["nano", "low", "max"]
    project_id: NotRequired[str]


class OwnerEffortRangeRequest(TypedDict):
    min: str
    recommended: str
    max: str
    project_id: NotRequired[str]


class OwnerSubagentsModeRequest(TypedDict):
    mode: Literal["off", "auto", "swarm"]
    project_id: NotRequired[str]


class RoomChoiceSnapshot(TypedDict):
    model_choice: ChatModelChoice
    model_choice_copied: bool
    processing_choice: ProcessingTier
    processing_choice_copied: bool
    processing_chosen_on: NotRequired[List[Union[str, bool]]]  # [model, use_local], [] unplaced, absent on legacy
    processing_connection: NotRequired[str]  # saved API revision
    processing_recipient: NotRequired[str]  # identity of the chosen server engine
    choice_generation: int


OrdinaryProcessingTier = Literal["", "standard", "fast", "economy"]


class PreviousRoomTier(TypedDict):
    processing_choice: OrdinaryProcessingTier
    processing_choice_copied: bool
    processing_chosen_on: NotRequired[List[Union[str, bool]]]  # [model, use_local], [] unplaced, absent on legacy
    processing_connection: NotRequired[str]  # saved API revision
    processing_recipient: NotRequired[str]  # identity of the chosen server engine


class RoomProcessingGroup(TypedDict):
    profile_scope: str  # carry unchanged from the read through both writes
    project_ids: List[str]
    expected: RoomChoiceSnapshot
    closed: NotRequired[bool]  # read
    processing_target: NotRequired[str]  # echo for set Fast on an API or server route, Follow Main or Rules
    if_target: NotRequired[str]  # the same target if explicitly returned
    previous: NotRequired[PreviousRoomTier]  # write receipt and restore input


class OwnerChatProcessingBatchRequest(TypedDict):
    """Read project_ids, optionally filtering by match_model. Set processing on those exact rooms
    under their read conditions. Restore earlier choices from a receipt. Bind only an unplaced legacy Fast
    from the original read on an identified subscription, without advancing the generation."""

    action: Literal["read", "set", "restore", "bind"]
    project_ids: NotRequired[Union[Literal["*"], List[str]]]
    match_model: NotRequired[str]
    rooms: NotRequired[List[RoomProcessingGroup]]
    processing: NotRequired[OrdinaryProcessingTier]


class RoomProcessingConflict(TypedDict):
    project_id: str
    reason: Literal["unavailable", "closed", "changed", "ultrafast"]


class OwnerChatProcessingBatchResponse(TypedDict):
    """Rooms read, or those actually changed, grouped by equal facts. Any conflict prevents a set.
    Restore and bind can succeed for some rooms with ok false. Bind also returns the matching after-states
    on exact repeats. Never repeat with a newer generation."""

    ok: bool
    rooms: List[RoomProcessingGroup]
    updated_count: NotRequired[int]
    unchanged_count: NotRequired[int]
    conflicts: NotRequired[List[RoomProcessingConflict]]
    archived_skipped_count: NotRequired[int]
    closed_skipped_count: NotRequired[int]
    following_main_skipped_count: NotRequired[int]
    rules_skipped_count: NotRequired[int]


class OwnerSafetyModeRequest(TypedDict):
    kind: NotRequired[Literal["your_work", "consciousness"]]
    mode: Literal["full", "light", "off"]


class OwnerSafetyRulesRequest(TypedDict):
    rules: str


class OwnerSafetyRulesResponse(SettingsReceipt):
    ok: bool
    rules: str


class OwnerSafetyModelRequest(TypedDict):
    """An Agents form may include its computer map with the roster; both keys need read tokens.

    A Vision or Consciousness form may combine its route/local choice with role maps under their read tokens.
    An independent route without maps uses the generic Settings writer.

    ``role_options`` scopes posted maps to one role. Each map must contain just its entry, with matching read tokens.
    For ``safety_recheck``, send only the second checker's model, account and explicitly chosen ``fast`` tier,
    with all three read tokens. An unmarked echo of Fast cannot carry it to a new payment source.

    ``project_retained_main_tier: true`` requires a Main model/local edit, the Main binding's read tokens,
    and only ``main`` (empty means Default) in the tier map. Under the write lock, the loader fills the
    other roles from launch and the kept old tier on their resulting routes. Without the flag, a map is
    a complete choice as sent. Missing retained source or stale conditions refuse the whole write.
    """

    settings: Dict[str, Any]
    if_unchanged: NotRequired[Dict[str, str]]
    recipient_confirmation: NotRequired[RecipientConfirmation]
    project_retained_main_tier: NotRequired[bool]
    role_options: NotRequired[Literal["main", "light", "safety", "vision", "consciousness", "deep_review", "safety_recheck"]]
    role_fast: NotRequired[str]
    fast_bind_id: NotRequired[str]  # as in SettingsSaveRequest, with only the saved tier or roster in settings
    agent_fast: NotRequired[str]  # as for SettingsSaveRequest, including reselecting the same Fast
    agent_processing: NotRequired[str]  # as for SettingsSaveRequest, including reselecting the same tier


class OwnerSafetyModelResponse(SettingsReceipt):
    ok: bool
    warnings: NotRequired[List[str]]  # the review pool's, as in ``SettingsSaveResponse``


class OwnerEnabledRequest(TypedDict):
    """``{enabled}`` as a JSON boolean: ``POST /api/owner/auto-grant``, ``/api/desktop/autostart``,
    ``/api/desktop/background`` and ``PATCH /api/claudexor/credential-profiles/...``. Send only this
    key: the two desktop routes refuse a body with any other (400)."""

    enabled: bool


class RecentWakeCheck(TypedDict):
    """One stored safety check, retaining both its chip and the tool it checked."""

    chip: str
    tool: str


_RecentWakeIdentity = TypedDict("_RecentWakeIdentity", {"as": NotRequired[Dict[str, Any]]})  # {label: str, owner: bool}


class RecentWake(_RecentWakeIdentity):
    """GET /api/consciousness recent_wakes: ledger-selected facts, never authored by the view."""

    task_id: str
    chat_id: Optional[int]
    cause: Literal["own", "focus"]
    place_label: str
    place_id: NotRequired[str]  # a focus wake's place, for its sheet
    conversation: str
    started_at: Optional[str]
    first_reply_at: NotRequired[Optional[str]]
    ended_at: Optional[str]
    live: bool
    phase: Literal["running", "waiting", "queued", "paused", "unknown", "working", "done", "warn", "error", "cancelled"]
    quiet: bool
    summary: NotRequired[str]
    note: Optional[str]
    tool_calls: NotRequired[Optional[int]]
    rounds: NotRequired[Optional[int]]
    checks: List[RecentWakeCheck]
    said_owner: NotRequired[bool]
    spoke_elsewhere: NotRequired[bool]  # a quiet wake that answered someone in another place: never labelled "no message"
    accounted_upper_bound_usd: NotRequired[Optional[float]]
    accounted_upper_bound_usd_with_children: NotRequired[Optional[float]]
    cost_presentation: NotRequired[Optional[CostPresentation]]
    cost_accounting_status: NotRequired[Literal["available", "unavailable"]]
    cost_accounting_error: NotRequired[str]
    cost_final: NotRequired[bool]
    cost_with_children_partial: NotRequired[bool]
    cost_custody: NotRequired[Optional[CostCustody]]
    unknown_unmetered: NotRequired[Optional[int]]
    non_final_rows: NotRequired[Optional[int]]
    reserved_usd: NotRequired[Optional[float]]
    unresolved_upper_bound_usd: NotRequired[Optional[float]]
    ledger_integrity_degraded: NotRequired[Optional[bool]]


class RecentWakesView(TypedDict):
    """Recent-wakes fields of /api/consciousness; status fields remain an open JSON shape."""

    recent_wakes: Optional[List[RecentWake]]
    recent_wakes_coverage: NotRequired[str]  # names the cap or the typed read failure; absent without a clock
    recent_wakes_coverage_notice: NotRequired[HostNotice]  # stable template and inert values beside the English fallback


class PlaceConnectRequest(TypedDict):
    """Connect Silent; ids default to empty. An instance label is prefixed with the service. An Add's note,
    description and circle_id land with a new place only; a connected one answers 409 place_exists."""

    connector: str
    account_id: NotRequired[str]
    conversation_id: NotRequired[str]
    label: NotRequired[str]
    note: NotRequired[str]
    description: NotRequired[str]
    circle_id: NotRequired[str]
    contribution_id: NotRequired[str]  # one of the connector's rows (``connectors[].contribution_id``)


class PlaceCircleChoice(TypedDict):
    """The circle a place is in and who placed it there; the words and their author are the circle's."""

    circle_id: str
    placed_by: str
    placed_at: str


class PlaceDescription(TypedDict):
    """A short purpose line under the place's name: never a rule or permission."""

    text: str
    author: str
    at: str


class CircleSummary(TypedDict):
    """One circle's words, authorship and model; an empty model inherits consciousness."""

    circle_id: str
    name: str
    text: str
    text_author: str
    text_at: str
    revision: int
    model: str


class CircleCreateRequest(TypedDict):
    """A new circle last in the order; its words are the owner's."""

    name: str
    text: NotRequired[str]
    model: NotRequired[str]


class CircleUpdateRequest(TypedDict, total=False):
    """Change name, words or model; expected_revision compares the circle's revision before writing."""

    name: str
    text: str
    model: str
    expected_revision: int


class CircleDeleteRequest(TypedDict, total=False):
    expected_revision: int


class PlaceIcon(TypedDict, total=False):
    """Sanitized host mark or SVG geometry; an unavailable mark is {}."""

    kind: Literal["host", "svg"]
    name: str
    svg: str


class PlaceReadiness(TypedDict):
    text: str
    tone: str


# A stored alias (`main`, `light`) reads as the model it resolves to now; `local` follows the slot's rule for an
# inherited or alias route, and a model of the place's own is never local here.
class PlaceModelRoute(TypedDict):
    """The model a place thinks with now, the scope that chose it, and whether that route is the local runtime."""

    value: str
    layer: Literal["place", "circle", "consciousness"]
    local: bool


class PlaceSummary(TypedDict):
    """One projection for list, write/conflict responses and the model's place map."""

    place_id: str
    connector: str
    provider: str
    account_id: str
    conversation_id: str
    label: str
    state: Literal["active", "silent", "paused"]
    quiet: NotRequired[Dict[str, str]]  # derived per read: {cause, word, note, door} while a cause keeps it quiet (5A)
    wakes: List[Dict[str, str]]
    notes: List[Dict[str, str]]
    owner_accounts: List[Dict[str, str]]
    working_folder: str
    model: str
    model_route: PlaceModelRoute
    context_topics: List[str]
    legacy_binding_ids: List[str]
    revision: int
    thread_id: str
    destination: str
    scope: str
    contribution_id: str
    reply_destination: Optional[Dict[str, str]]
    icon: PlaceIcon
    readiness: PlaceReadiness
    wake_suggestions: List[str]
    wake_review: NotRequired[Literal["pending", "ambiguous"]]
    unpublished_signals: NotRequired[List[str]]  # declared signals a save refuses until the connector is on
    facts: NotRequired[List[Any]]
    source: NotRequired[Dict[str, Any]]
    settings: NotRequired[str]
    safety_mode: Literal["off", "light", "full"]
    labels: Dict[str, str]
    rooms: Optional[List[Dict[str, Any]]]
    unanswered: Optional[int]  # open focus turns, not owed replies
    last_activity_at: str
    activity_coverage: str
    spent_24h_usd: Optional[float]
    account_candidates: List[Dict[str, Any]]
    shared_owner_accounts: List[Dict[str, str]]  # confirmed in another place of this bot/app; count here
    circle: Optional[PlaceCircleChoice]
    description: Optional[PlaceDescription]
    # A linked Ouroboros (connector "ouroboros", peer_links): my human's two stored choices; what is in effect now
    # beside them, derived on every read ({messages, assignments: true | false | null when the link registry cannot
    # be read, reason: "" | unlinked | revoked | code_check_pending | paused | not_mine | may_not_start | silent |
    # panic | unknown}); the host's line stating both; and its link (id, six-digit code and whether it was confirmed
    # here, when made or revoked, since when the other side no longer knows it); never a key or a hash.
    peer: NotRequired[Optional[Dict[str, bool]]]
    peer_effective: NotRequired[Dict[str, Any]]
    peer_facts: NotRequired[str]
    link: NotRequired[Optional[PeerLinkView]]
    # The owner's GET /api/places only (place_projection.peer_works): the work this link's letters started here whose
    # record changed last, not the latest acceptance. {task_id, title, status, phase, from, room_chat_id}: phase
    # is the stored outcome projection (or paused; empty means unknown), from is the label recorded at acceptance,
    # and room_chat_id is null without a recorded room. Null when none was accepted, {unknown: true} on an unread store.
    peer_work: NotRequired[Optional[Dict[str, Any]]]
    # Likewise only there (place_projection.peer_rooms): while its arrival index lists no room, {room_chat_id,
    # wrote_at} names the room this side wrote to and its newest message receipt there. Null if a room is listed or
    # this side has no receipt there; {unknown: true} when history cannot be read now.
    peer_room: NotRequired[Optional[Dict[str, Any]]]


class PlaceDisconnectRequest(TypedDict, total=False):
    expected_revision: int


class PlaceRoomSummary(TypedDict):  # not a complete remote-provider history
    """One captured local conversation; an unknown open-focus count stays null."""

    room_chat_id: int
    unanswered_count: Optional[int]
    address: str
    label: Optional[str]  # latest captured arrival's conversation title/name, absent stays null
    last_at: str  # latest captured arrival, not latest remote message or outgoing receipt
    conversation_id: str
    thread_id: str


class PlaceRoomsCoverage(TypedDict):
    """Discovery scope and store-wide chat import/gaps, not provider completeness."""
    discovery: Literal['arrivals']
    importing: bool
    gaps: bool


class PlaceRoomsResponse(TypedDict):
    place_id: str
    rooms: List[PlaceRoomSummary]
    coverage: PlaceRoomsCoverage


class PlaceOwnerAccountRequest(TypedDict):
    """Confirm a person; omitted account_id uses the place's account."""

    platform_actor_id: str
    label: NotRequired[str]
    account_id: NotRequired[str]


class PlaceOwnerAccountRemoval(TypedDict):
    """One listed confirmation: send the account_id the place lists it with; omitted, the place's account."""

    platform_actor_id: str
    account_id: NotRequired[str]


class PlaceUpdateRequest(TypedDict, total=False):
    """Atomic owner choices. Send a nonempty body; expected_revision compares before writing."""

    state: Literal["active", "silent", "paused"]
    wakes: List[str]
    add_note: str
    remove_note: str
    working_folder: str
    model: str
    confirm_owner_account: PlaceOwnerAccountRequest
    revoke_owner_account: Union[str, PlaceOwnerAccountRemoval]  # a bare id: its confirmation for the place's account
    peer: Dict[str, bool]  # a linked Ouroboros's {mine, may_start}: my human's door only
    circle_id: str  # "" takes it out of its circle
    description: str  # "" clears it
    expected_revision: int


class SettingsSecretRequest(TypedDict, total=False):
    """``POST /api/settings/secret``: exactly one selector, ``{key}``, ``{mcp_server_id}``,
    ``{mcp_server_id, header_name}`` or ``{connection, field}`` (an added API key ``kind@name`` and
    one of its secret fields). Reads one stored secret on purpose; writes nothing."""

    key: str
    mcp_server_id: str
    header_name: str
    connection: str
    field: str


class SettingsSecretResponse(TypedDict):
    value: str  # "" when the secret is not set; answered with Cache-Control: no-store


class ChatUploadDeleteRequest(TypedDict):
    """``DELETE /api/chat/upload``: only a pending upload (one no message accepted yet) is deleted."""

    filename: str  # the stored id ``POST /api/chat/upload`` returned


class ChatUploadDeleteResponse(TypedDict):
    ok: bool
    filename: str


class ProjectListResponse(TypedDict):
    """``GET /api/projects``: up to 200 active/deleting projects by newest message (``?all=1``: all).
    ``?id=`` selects an active/deleting project, ``?chat_id=`` the room's active project; no match returns none.
    Compact ProjectEntry rows as in ``GET /api/state``, including the effective tier and its target.
    Missing ``has_thread_activity`` means that activity is unknown."""

    projects: List[ProjectEntry]
    media_recipients: NotRequired[Dict[str, str]]  # one room's read: its own model's word, as ``GET /api/state`` spells it
    complete: NotRequired[bool]  # ``?all=1`` only: its registry read covered every row; only true proves an absence
    profile_scope: NotRequired[str]  # the serving generation's frozen data-profile scope, as history's; absent: none


class ProjectPageRequest(TypedDict):
    """``POST /api/projects/page``: send ``next_key`` as ``after`` with unchanged ``mode`` and ``query``.
    ``limit`` is 1..200 ordinary rooms (default 50; ``cli`` default 30). ``keep`` lists chat ids to
    refresh even outside the search."""

    mode: Literal["browse", "find", "cli"]
    query: NotRequired[str]
    after: NotRequired[Optional[str]]
    limit: NotRequired[int]
    keep: NotRequired[List[int]]


class ProjectSummary(TypedDict):
    """One compact Project row returned by ``POST /api/projects/page``.
    Only a complete history can establish ``has_thread_activity=false``; absent means unknown."""

    id: str
    name: str
    name_is_fallback: bool
    pinned: bool
    chat_id: int
    working_dir: str
    cognition: _contracts.ProjectCognition
    model_choice: ChatModelChoice
    processing_choice: ProcessingTier
    processing_target: NotRequired[str]
    processing_withheld: NotRequired[Literal["fast", "ultrafast"]]
    processing_choice_copied: NotRequired[Literal[True]]
    provenance: str
    last_active_at: str
    last_message_at: NotRequired[str]
    last_message_source: NotRequired[Literal["message", "created"]]
    closed: NotRequired[_contracts.ProjectClosure]
    lifecycle: Literal["active", "deleting"]
    routing_generation: int
    visible_revision: int
    delete_error: str
    has_thread_activity: NotRequired[bool]


class ProjectPageResponse(TypedDict):
    """``complete`` describes registry coverage only: whether the registry read covered every row
    (only ``true`` proves registry absence). History gaps do not affect ``complete``, ``total`` or
    ``remaining``; missing ``has_thread_activity`` remains unknown while ``catalog_revision`` still
    tracks registry, order and history coverage. Only ``null`` ``next_key`` ends the readable slice.
    ``total`` counts all matches and ``remaining`` counts ordinary matches past this page even if
    present in ``keep`` (both ``null`` when ``complete`` is ``false``)."""

    projects: List[ProjectSummary]
    basis: Literal["message", "activity"]
    next_key: Optional[str]
    complete: bool
    remaining: Optional[int]
    total: Optional[int]
    catalog_revision: Optional[str]
    profile_scope: NotRequired[str]


class ProjectCreateResponse(TypedDict):
    """``POST /api/projects`` returns the full registry row. Existing id and no source: ``created=false``,
    no change or announcement. ``init_git_warnings``/``init_git_skipped`` name attach-snapshot omissions."""

    project: ProjectEntry
    init_git_warnings: NotRequired[List[Any]]
    init_git_skipped: NotRequired[List[str]]  # first 50 exclusions
    init_git_skipped_total: NotRequired[int]
    init_git_skipped_truncated: NotRequired[bool]


class ProjectUpdateRequest(TypedDict, total=False):
    """``POST /api/projects/{project_id}/update``: name, pin or closure; at least one."""

    name: str  # 1 to 80 characters
    pinned: bool
    closed: bool  # true closes as owner; false removes the closure record


class ProjectUpdateResponse(TypedDict):
    project: Optional[ProjectEntry]


class ProjectFromTaskRequest(TypedDict):
    """``POST /api/projects/from-task``. Leave ``id`` out: the server owns the default destination (``task-<task_id>``,
    or a bounded id from a long task id; the truncated id older browsers sent without ``name`` reads as it) and a
    request naming no other room joins the project the task's work already has. Any other ``id`` is kept as sent;
    ``project_id`` is an alias of ``id``. Without ``name`` a new project needs a proven title or one successful Light
    call from the captured opening; a refusal leaves the work in Main and its ``error`` is the sentence to show."""

    task_id: str
    id: NotRequired[str]
    project_id: NotRequired[str]
    name: NotRequired[str]
    objective_hint: NotRequired[str]  # legacy input; ignored for naming


class _ProjectTaskSourceInput(TypedDict, total=False):
    """This binding's retained card-answer facts, not its display text. Old records can omit facts."""

    source: str
    content: str
    source_task_id: str
    quiz_id: str
    card_id: str
    pressed: str
    submitted_values: Dict[str, Any]
    entered_fields: List[str]
    form: Optional[bool]  # true: form; false: button; null or absent: kind not established


class ProjectTaskBinding(TypedDict, total=False):
    """The task's immutable binding to its project."""

    task_id: str
    project_id: str
    project_chat_id: int
    bound_at: str
    source_ref: Dict[str, Any]  # the owner message the task came from
    origin_absent: Any  # present instead of source_ref when no origin message is known
    source_text: str
    source_projectable: bool
    source_attachments: List[Dict[str, Any]]
    source_channel: str
    source_text_placeholder: bool
    source_input: _ProjectTaskSourceInput


class ProjectFromTaskResponse(TypedDict):
    """``handoff_id`` is derived by the core from the project, the task and its origin message, so a
    repeat for the same task answers the same id; it is not a caller key. ``adopted`` is true when
    the task joined a project its work already had. ``handoff_receipt``: durable, already_delivered,
    unregistered, unavailable, unbound, origin_unproven or not_routable."""

    project: ProjectEntry
    binding: ProjectTaskBinding
    adopted: bool
    handoff_receipt: str
    handoff_id: str


class FileBrowserEntry(TypedDict):
    """One ``GET /api/files/list`` row; the folder's own before its hidden dot entries, directories first in each."""

    name: str
    path: str  # relative to the file-browser root, as every other files route takes it
    type: Literal["dir", "file"]
    is_symlink: bool
    size: NotRequired[int]  # files only


class FileBrowserListResponse(TypedDict):
    """``GET /api/files/list``: one directory of the file-browser root, at most 500 entries
    (``truncated``); ``?filter=`` keeps the names that contain it, ignoring case, before that cap
    (``filter`` says what was matched, ``""`` for none). The root is the configured file-browser
    folder; a loopback request without one browses the home folder, a remote one is refused (400)."""

    root_path: str
    path: str
    display_path: str
    parent_path: Optional[str]
    breadcrumb: List[Dict[str, str]]  # {name, path}
    entries: List[FileBrowserEntry]
    truncated: bool
    filter: str
    default_path: str
    default_display_path: str


class FileBrowserReadResponse(TypedDict):
    """``GET /api/files/read``. ``truncated``: ``content`` is for viewing and never to be written back: it is not the whole
    file or not surely its text; ``read_only`` names why (absent on older cores). An image or PDF carries
    ``media_type`` and a ``content_url`` instead of text."""

    root_path: str
    path: str
    display_path: str
    name: str
    size: int
    is_text: bool
    is_image: bool
    is_pdf: bool
    content: str
    truncated: bool
    # Text only. size: more than 256 KiB or 120,000 characters, the rest left out; encoding: it holds a NUL, or bytes
    # that are not UTF-8 and stand in ``content`` as U+FFFD. Empty: ``content`` is the file, byte for byte.
    read_only: NotRequired[List[Literal["size", "encoding"]]]
    media_type: NotRequired[str]
    content_url: NotRequired[str]  # /api/files/content?path=...


class FileMkdirRequest(TypedDict):
    name: str
    path: NotRequired[str]  # the parent directory, default "."


class FileWriteRequest(TypedDict):
    """Writes ``content`` as sent, in UTF-8 with its own line breaks, over whatever is there: repeating it is safe, and
    the file keeps its mode. ``create: true`` allows a new file but claims no free name; ``upload`` does. ``expected``
    is the text the edit began from: a file that holds neither it nor ``content`` by now stays as it is (409)."""

    path: str
    content: str
    create: NotRequired[bool]
    expected: NotRequired[str]


class FilePathRequest(TypedDict):
    """``POST /api/files/delete``: a directory is deleted recursively, of a link only the link; a repeat answers 404.
    ``type`` is what the list showed (``symlink`` for a link): an entry that is another kind by now is not deleted (409)."""

    path: str
    type: NotRequired[Literal["dir", "file", "symlink"]]


class FileTransferRequest(TypedDict):
    """``POST /api/files/transfer``: a repeated copy answers 409 (the target exists), a repeated
    move 404 (the source is gone)."""

    source_path: str
    destination_dir: NotRequired[str]  # default "."
    mode: NotRequired[Literal["copy", "move"]]  # default copy


class FileChangeResponse(TypedDict, total=False):
    """Answer of the file-browser writers: upload and write ``{ok, path, display_path, name,
    size}`` (write adds ``created`` for a new file), mkdir ``{..., name, type: "dir"}``, transfer
    ``{ok, mode, path, display_path, name, type}``, delete ``{ok, path, type}``."""

    ok: Required[bool]
    path: Required[str]
    display_path: str
    name: str
    size: int
    type: str  # dir | file | symlink
    mode: Literal["copy", "move"]
    created: bool


class FilePathExistsResponse(TypedDict):
    """A 409 from mkdir, transfer or upload, or of a write whose ``expected`` text is no longer there (``file_changed``);
    the original error stays available to legacy readers."""

    error: str
    code: Literal["path_already_exists", "file_changed"]
    name: str  # literal destination leaf


class ScheduleTriggerRequest(TypedDict):
    """A watch request edits an existing watch: a new label, longer interval or fewer runs.

    Start from the listed public trigger; the bound read stays on the server.
    """

    type: Literal["cron", "once", "watch"]
    expr: NotRequired[str]  # cron: five fields
    run_at: NotRequired[str]  # once: an ISO 8601 instant
    tool: NotRequired[str]
    mode: NotRequired[Literal["change", "equals", "key", "windows"]]
    interval_minutes: NotRequired[int]
    max_runs: NotRequired[int]
    label: NotRequired[str]
    path: NotRequired[List[Union[str, int]]]


class ScheduleTaskTemplate(TypedDict, total=False):
    """What a schedule starts: an ordinary task, never a workspace or drive field."""

    type: Literal["task"]
    text: str
    description: str
    context: Optional[str]
    priority: int
    metadata: Dict[str, Any]
    project_id: Optional[str]
    chat_id: Optional[int]
    reasoning_effort: str


class ScheduleUpsertRequest(TypedDict, total=False):
    """``POST /api/schedules``. A new ``id`` creates, an existing one edits; without an ``id`` a
    repeat creates another schedule. ``cron`` is accepted as an alias of ``trigger.expr``."""

    id: str
    name: str
    description: str
    enabled: bool  # default true
    timezone: str  # an IANA name
    until: str  # cron: the exclusive end, an ISO 8601 instant with its UTC offset; omitted keeps it, "" is no end
    trigger: Required[ScheduleTriggerRequest]
    task: ScheduleTaskTemplate
    reason: str


class ScheduleActionRequest(TypedDict):
    """``POST /api/schedules/{schedule_id}/action``: a lifecycle action governs future runs and
    never stops a run already admitted."""

    action: Literal["disable", "delete", "restore", "make_owner"]
    reason: str
    expected_hold_id: NotRequired[str]
    relation: NotRequired[str]
    expected_assignment_revision: NotRequired[str]  # required for make_owner; echo the listed definition's revision
    history_only: NotRequired[bool]  # Restore to Finished or release the exact hold on ended history


# `accept_unknown` returns the opaque IDs of the refusal's `acceptable_unknown`, never reconstructed ones;
# accepting a delegated start (it needs `reason`) means its external work and costs may continue.
# `expected_panic_hold_id` comes from `panic_recovery[].panic_hold_id`; a changed or used stop answers 409
# `panic_selection_changed`.
class TaskResumeRequest(TypedDict, total=False):
    """Resume one saved task. A Panic group selection sends only the observed hold ID.
    Every field must have its declared type; a malformed body (e.g. a non-string ``reason``) answers 400
    naming the field before any attempt."""

    accept_unknown: List[str]
    reason: str
    expected_panic_hold_id: str


class TaskResumeResponse(TypedDict, total=False):
    """``POST /api/tasks/{task_id}/resume`` after budget, owner, sleep or technical authority pause. The other keys say which
    resume path ran (``same_generation``, ``owner_pause_released``, ``never_started``, ``warm``,
    ``grant_id``, ``held_siblings``, ``snapshot_persisted``, ``exact_continuation``,
    ``grant_generation``, ``paused_duration_sec``, ``eligible_descendants``, ``late_phase``).
    Not idempotent; read the task after an unclear answer. Refusals use ``ErrorResponse``:
    proven exhaustion is 409, while ``root_accounting_unavailable`` is 503 marked
    ``resume_refused: true``. An unmarked 503 is unconfirmed."""

    ok: Required[bool]
    task_id: Required[str]
    root_task_id: str
    late_phase: Literal["resumed", "settled"]
    tree_only: bool
    owner_pause_released: bool
    snapshot_persisted: bool
    exact_continuation: bool
    grant_id: str
    grant_generation: int
    paused_duration_sec: float
    consciousness_resume: Dict[str, float]  # additional_usd (decided at the wake's own allowance grant), available_now_usd (what the total budget leaves of it); observations, not a reservation
    eligible_descendants: List[str]
    held_siblings: List[str]
    rebound_held_siblings: List[str]
    released_hold: str
    # A Continue whose earlier attempt's writers all still run returned to its own writer hold: it starts by itself
    # once ``blockers`` (that census) settle, unless a newer Pause, Stop or Panic replaces the wait.
    held: bool
    blockers: List[Dict[str, Any]]
    accepted_start_risks: List[Dict[str, Any]]
    # The still-closed Pause's census settled without these unreadable rows nothing ties to the task:
    # {"rows": [{"task_id", "reason"}] (at most 20), "count"}; ``message`` words them.
    membership_gaps: Dict[str, Any]
    # The Project hold it left or that keeps it queued (``project_hold_fact``) with ``explanation``, its whole
    # sentence; ``message`` says it (``work_stop.resume_outcome``).
    project_admission_hold: Dict[str, Any]
    message: str


# Resolve shared shapes after either module has finished loading.
from ouroboros.gateway import contracts as _contracts  # noqa: E402
from ouroboros.gateway.contracts import ProjectEntry  # noqa: E402

__all__ = [
    "ServedUiState", "UiPublicConfigResponse",
    "SetupStep", "SetupProviderField", "SetupKimiEffortProfile", "SetupKimiEffort", "SetupProviderProfile",
    "SetupModelSlot", "SetupModeChoice",
    "SetupLocalRoutingMode", "SetupBudgetField", "SetupSubscriptionField", "SetupContract",
    "SetupLocalPreset", "RetainedTier", "SetupInitialState", "SetupConsciousnessOffer", "SetupSpendingLimit", "SetupBootstrap", "OnboardingBootstrapResponse",
    "OnboardingProgramFailure",
    "FastBindIds", "SettingsSaveRequest", "SettingsChange", "SettingsReceipt", "SettingsTiming", "SettingsRestartState",
    "SettingsReadResponse", "MainMemoryBudgetResponse", "SettingsPolicyAxis", "SettingsPolicyState", "SettingsDeploymentChecker", "SettingsDeploymentRequirement", "SettingsDeploymentExtensions",
    "SettingsDeploymentPolicy", "SettingsWriteRefusal",
    "AuthLoginRequest", "AuthLoginResponse",
    "ContractBody", "ContractHttpEntry", "ContractWsEntry", "ContractWs", "GatewayContractResponse",
    "MainBindingConditions", "MainChatChoice",
    "OwnerChatProcessingBatchRequest", "OwnerChatProcessingBatchResponse",
    "OwnerRuntimeModeRequest", "OwnerContextModeRequest", "OwnerEffortRangeRequest", "OwnerSubagentsModeRequest", "OwnerChatModelRequest", "ChatModelChoice", "ChatModelRoute", "OwnerChatModelResponse",
    "RecipientChecker", "RecipientConfirmation", "RecipientEngine", "RecipientRoute", "RecipientsPreview", "OwnerChatProcessingRequest", "OwnerChatProcessingResponse", "OwnerSafetyModeRequest", "OwnerSafetyRulesRequest", "OwnerSafetyRulesResponse", "OwnerSafetyModelRequest", "OwnerSafetyModelResponse", "OwnerEnabledRequest",
    "RecentWake", "RecentWakeCheck", "RecentWakesView",
    "PlaceConnectRequest", "PlaceIcon", "PlaceReadiness", "PlaceModelRoute", "PlaceSummary", "PlaceDisconnectRequest",
    "PlaceOwnerAccountRequest", "PlaceUpdateRequest", "PlaceCircleChoice", "PlaceDescription",
    "CircleSummary", "CircleCreateRequest", "CircleUpdateRequest", "CircleDeleteRequest",
    "SettingsSecretRequest", "SettingsSecretResponse", "ChatUploadDeleteRequest", "ChatUploadDeleteResponse",
    "ProjectListResponse", "ProjectCreateResponse", "ProjectUpdateRequest", "ProjectUpdateResponse",
    "ProjectPageRequest", "ProjectSummary", "ProjectPageResponse",
    "ProjectFromTaskRequest", "ProjectTaskBinding", "ProjectFromTaskResponse",
    "FileBrowserEntry", "FileBrowserListResponse", "FileBrowserReadResponse", "FileMkdirRequest", "FileWriteRequest", "FilePathRequest",
    "FileTransferRequest", "FileChangeResponse", "FilePathExistsResponse",
    "ScheduleTriggerRequest", "ScheduleTaskTemplate", "ScheduleUpsertRequest", "ScheduleActionRequest",
    "TaskResumeRequest", "TaskResumeResponse",
]
