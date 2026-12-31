"""``/api/state`` work projection contracts (v1): one row per work, one rollup per room, and the owner's model and
tier writes those rows and rooms carry (re-exported by ``client_contracts``).

Descriptive, not runtime validation. The frozen census
(``active_chat_activities``) stays beside these fields unchanged (docs/architecture/11-frozen-contracts-v1.md).
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

try:  # Python 3.11+
    from typing import NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import NotRequired, TypedDict  # type: ignore[assignment]

from ouroboros.cost_projection import CostPresentation


class ChatModelRoute(TypedDict):
    """A model route shared by room choices, Main and owner recents."""

    model: str
    use_local: bool


class ComputerEntry(TypedDict):
    """One saved computer (a remote Claudexor engine reached over SSH) as settings name it; no host contacted."""

    name: str
    label: str
    enabled: bool  # false: "Accepts new sessions" is off; running sessions finish
    trusted: bool  # the owner's consent, bound to the store its check proved (``remote_engines.trust_store``)
    unconfirmed: NotRequired[List[str]]  # scopes Main and its following roles reach there now with no consent


class RecipientConfirmation(TypedDict, total=False):
    """The owner's answer about a server engine, beside a change (``remote_recipients``): ask for the preview
    (``preview: true``, nothing saved) or answer one with its ``fingerprint``; ``checker`` when Safety would move;
    ``engine`` names what already routes to that engine with no consent."""

    preview: bool
    fingerprint: str
    checker: Literal["keep", "send"]
    engine: str
    media_scope: Literal["main", "vision", "main_chat", "room", "work"]


class RecipientRoute(TypedDict):
    """What starts going to one recipient: the scope (``main``, ``safety``, ``light``, ``vision``,
    ``consciousness``, ``main_chat`` or ``room`` for a chat's own model, ``work`` or ``work_safety`` for one work's calls or checks), the
    role and model it is, and in which words."""

    scope: str
    role: str
    model: str
    carries: str
    follows: NotRequired[str]  # an empty slot follows ``main`` (Safety: ``light``, then Main)
    room: NotRequired[str]
    room_name: NotRequired[str]
    rooms_following: NotRequired[List[str]]  # Main's scope: the rooms that follow Main now
    media: NotRequired[bool]  # this confirmation adds (true) or removes (false) the media extension


class RecipientEngine(TypedDict):
    """One recipient: a server engine as this Mac reaches it (address, home, the store and SSH principal its trust is
    bound to) and the model source used there; another source is another recipient."""

    engine: str
    label: str
    ssh_host: str
    engine_home: str
    store: str
    principal: str
    source: str
    sends: List[RecipientRoute]


class RecipientChecker(TypedDict):
    """Where Safety's checks go when the change would move them: the checker it has now (``previous``: its model,
    place, what it follows and ``readiness`` configured, missing or unknown) and whether each answer is open here."""

    previous: Dict[str, Any]
    keep: bool
    send: bool
    keep_reason: NotRequired[str]
    send_reason: NotRequired[str]


class RecipientsPreview(TypedDict):
    """What newly goes to server engines with no consent (``remote_recipients``); ``needed`` when the owner must
    answer it; ``checker`` when Safety's checks would move."""

    needed: bool
    recipients: List[RecipientEngine]
    fingerprint: str  # "" when nothing needs an answer
    checker: NotRequired[RecipientChecker]


class ComputersState(TypedDict):
    """``/api/state``'s ``computers``: where new agent sessions start (``remote_placement.state_view``)."""

    this_computer: str  # this computer's own name (``remote_identity.this_computer_name``)
    new_sessions: str  # the Settings default: "" or "local" for this computer, else a computer's name
    agents: Dict[str, str]  # each agent's own Computer, ``{subagent_id: name}``
    engines: List[ComputerEntry]
    order: str  # the one sentence naming the order of the three levels


class ComputersFields(TypedDict):
    """``/api/state``'s placement field, inherited by ``contracts.StateResponse`` (``remote_placement``)."""

    computers: Optional[ComputersState]  # where new agent sessions start; null: unread, never "this computer"


# The owner's cited words or pressed label, kept as authored (CLIENT_CONTRACT §5).
class CitedModelWords(TypedDict):
    """Up to 1024 Unicode characters of the verified span; clipped says whether more was retained."""

    text: str
    clipped: bool


# A work's primary route and whose choice it is.
class WorkPrimaryRoute(ChatModelRoute):
    basis: str  # Followed role | room | owner | owner_words | owner_press | mind | fallback | place | circle | presence | rules | unknown (legacy departure).
    # Only an undecided rules projection carries an empty model; then use_local has no route to qualify.
    cited: NotRequired[CitedModelWords]
    copied: NotRequired[Literal[True]]  # ``room`` only: the model the room started with, never chosen there by its owner
    own: NotRequired[Literal[True]]  # ``mind`` only: the work's own model by Ouroboros's decision, no passing switch


class WorkPendingRoute(ChatModelRoute):
    """The next route's scope, when known separately from the acting route's."""

    basis: NotRequired[str]
    cited: NotRequired[CitedModelWords]
    own: NotRequired[Literal[True]]


class WorkRetryRoute(ChatModelRoute):
    """Return and Wait's destination. A followed role moves with Settings. A wait_card choice stays fixed."""

    basis: NotRequired[str]


# Departures by fallback, mind switch or owner wait-card switch carry `since` and `cause`, with
# `basis` respectively `fallback`, `mind` or `owner`. A wait-card switch has `cause=wait_card`.
class WorkLead(WorkPrimaryRoute):
    """Acting route and chooser; a departure names the primary it left."""

    role: NotRequired[str]  # a fallback's chain row (`fallback:<n>`, n from 0): tells apart two rows of one model.
    primary: NotRequired[WorkPrimaryRoute]
    since: NotRequired[str]  # an ISO instant in UTC.
    cause: NotRequired[str]  # a short code or phrase: `switch_model`, a failure's code, `configured fallback`.
    pending: NotRequired[WorkPendingRoute]
    retry_target: NotRequired[WorkRetryRoute]  # Return/Wait destination when its route or scope differs from primary.


ProcessingTier = Literal["", "standard", "fast", "economy", "ultrafast"]  # '' = no tier of its own: the default resolution


class ProcessingTiers(TypedDict):
    """Main's own tier ('' = none: Main takes the default) and the default every lead pays (Settings values)."""

    main: ProcessingTier
    default: Literal["", "standard", "fast", "economy"]


class ProcessingReceipt(TypedDict):
    """One call's processing as its receipt states it: what was asked, sent and seen (``_usage_response``), the
    provider's own words beside the folded ones (an older Codex reports ``ultrafast`` it folds into ``fast``)."""

    requested: Optional[str]
    submitted: Optional[str]
    submittedNative: NotRequired[Optional[str]]
    observed: str  # standard | fast | economy | ultrafast | mixed | unknown
    observedNative: NotRequired[List[str]]
    reason: Optional[str]  # processing_not_submitted, submitted_mode_differs, provider_mode_changed


class WorkProcessing(TypedDict):
    """A root's own tier (its room's at admission, or the owner's card act; '' = the default resolution) and the
    newest call's receipt this host saw, so a choice is never shown as what ran."""

    choice: ProcessingTier
    resolved: NotRequired[ProcessingTier]  # server resolver, including the acting fallback row
    source: NotRequired[Literal["room", "owner"]]
    last: NotRequired[ProcessingReceipt]
    # A tier the work carries for one confirmed destination (the Main chat's Ultrafast). ``bound``: its calls go
    # there, so ``choice`` is that tier for them alone (its helpers and calls elsewhere take the default resolution).
    # ``withheld``: the saved tier lacks matching payment or destination evidence on this route.
    # Its ``choice`` is '' and calls take the default resolution.
    bound: NotRequired[Literal[True]]
    withheld: NotRequired[ProcessingTier]
    processing_target: NotRequired[str]  # opaque token for a new card act on the shown route
    # ``task_attempt``: the physical attempt these facts are of, whenever the host knows it (``captured_task_attempt``:
    # a first direct turn's 0, never its queue's 1), as its ending names it; ``standard_retry``: that attempt's provider
    # answered the host's Standard resend (``terminal_projection.mark_standard_retry``).
    standard_retry: NotRequired[Literal[True]]
    task_attempt: NotRequired[int]


class WorkLeadFields(TypedDict):
    lead: NotRequired[WorkLead]
    processing: NotRequired[WorkProcessing]


class TaskModelCondition(ChatModelRoute):
    """The work's primary and recorded tier. Null means no act or no recorded attempt, never any value."""

    task_attempt: Optional[int]
    model_request_id: Optional[str]
    processing_request_id: Optional[str]
    source: Literal["default", "room", "owner"]
    tier: ProcessingTier
    chosen_on: NotRequired[Optional[List[Union[str, bool]]]]  # null if absent, [] if explicitly unknown


class TaskFallbackCondition(ChatModelRoute):
    """The fallback on the card, including its chain row when published. Return and Wait also name the target."""

    role: NotRequired[str]
    primary: NotRequired[WorkRetryRoute]


# One act on a work's model (POST /api/tasks/{task_id}/model): `set` gives it a model, `follow` returns
# it to Main; `return`, `wait` and `keep` leave a fallback; `processing` sets its own tier from its next
# call ('' = Default).
class TaskModelRequest(TypedDict):
    request_id: str  # a retry of the same act carries the same id.
    action: Literal["set", "follow", "return", "wait", "keep", "processing"]
    model: NotRequired[str]  # `set` only.
    use_local: NotRequired[bool]  # `set` only.
    processing: NotRequired[ProcessingTier]  # action ``processing`` only: the work's own tier from its next call
    recipient_confirmation: NotRequired[RecipientConfirmation]  # set or keep on a server engine
    if_fallback: NotRequired[TaskFallbackCondition]  # keep, return or wait, unchanged on confirmation and retry
    if_current: NotRequired[TaskModelCondition]  # bulk set, follow or processing, on active work
    if_target: NotRequired[str]  # processing_target of the displayed lead, or of the primary with if_current
    bind_existing: NotRequired[Literal[True]]  # conditional proof of a previous local subscription Fast
    restore_source: NotRequired[Literal["default", "room", "owner"]]  # conditional processing only, also at rest


class TaskModelResponse(TypedDict):
    ok: Literal[True]
    task_id: str
    applied: Literal["next_step", "at_start", "on_continue"]  # on_continue leaves the ended attempt unchanged
    lead: NotRequired[WorkLead]  # every model act
    processing: NotRequired[WorkProcessing]  # a tier act


class TaskModelSuccessor(TypedDict):
    """A matching Continue admission already took the decision. Check the successor separately."""

    error: str
    task_id: str
    reason_code: Literal["already_continued"]
    successor_task_id: str


class TaskModelRecipientRefusal(TypedDict):
    """409 before a model act is accepted: preview or consent needed for a server engine."""

    error: str
    task_id: str
    reason_code: Literal["remote_recipient_unconfirmed", "remote_recipient_preview"]
    recipients: RecipientsPreview


class ChatModelChoice(TypedDict):
    """A room follows Main or chooses a route; a reference is never the same model pinned."""

    kind: Literal["main", "model", "rules"]
    model: NotRequired[str]  # kind ``model`` only: the raw route, its source included
    use_local: NotRequired[bool]  # kind ``model`` only
    fallback: NotRequired[Dict[str, Any]]  # saved ordinary choice on a Rules room; never supplied by a writer's caller
    fallback_copied: NotRequired[bool]


class MainChatChoice(TypedDict):
    """The Main chat's own model and tier for new work there (``/api/state`` ``main_chat``). A new room starts once on
    the model new work here runs on then (this choice, or Main's route while it follows Main) unless its start set
    one, and on this tier unless it is Ultrafast. ``main_route`` and ``processing_tiers.main`` stay Main the role's."""

    model_choice: ChatModelChoice
    processing_choice: ProcessingTier
    # A saved acceleration without matching proof on the current destination. New work takes Default.
    processing_withheld: NotRequired[Literal["fast", "ultrafast"]]
    processing_target: NotRequired[str]


class MainBindingConditions(TypedDict):
    """``GET /api/settings`` read tokens of Main's binding as the owner was shown it, compared under the writer's lock
    (``409:settings_changed_elsewhere`` when one moved); ``connection`` is the shown ``_meta.connections[].revision``
    of the API connection the written route sends to."""

    OUROBOROS_MODEL: str
    USE_LOCAL_MAIN: str
    OUROBOROS_MODEL_ACCOUNTS: str
    OUROBOROS_MODEL_PROCESSING_PREFERENCES: str
    # JSON [model, local, pin, store, fingerprint]; a named server pin also carries its observed tier as the sixth
    # field ("listed" or "unknown"). Auto binds no membership.
    ultrafast: NotRequired[str]
    connection: NotRequired[str]  # required where Ultrafast is written or carried on an API connection


class OwnerChatModelRequest(ChatModelChoice):
    """``POST /api/owner/chat-model``: the model new work starts on in the named Project, or with ``scope`` in the
    Main chat (a new room starts on it unless its start set one). It never writes Main the role: a body naming
    neither is an older page's write of that role and is refused (400, reload). A server model can return 409 with
    the exact recipient to show; repeat the same choice with ``recipient_confirmation`` to confirm only the named
    chat or room."""

    project_id: NotRequired[str]
    scope: NotRequired[Literal["main_chat"]]  # the Main chat's own choice; never beside project_id
    recipient_confirmation: NotRequired[RecipientConfirmation]
    routing_revision: NotRequired[str]  # state.model_routing.revision when selecting Rules


class ModelRoutingToolBinding(ChatModelRoute):
    reads: List[Literal["conversation", "decisions", "attachments", "memory"]]


class ModelRoutingOption(ChatModelRoute):
    id: str
    name: str


class ModelRoutingPolicy(TypedDict):
    router: str
    rules: str
    evaluator: ChatModelRoute
    options: List[ModelRoutingOption]
    default: str
    reads: List[Literal["conversation", "decisions", "attachments", "memory"]]


class ModelRouterEntry(TypedDict):
    id: str
    title: str
    description: str
    available: bool
    reason: str


class PluginModelToolEntry(TypedDict):
    skill: str
    title: str


class ModelRoutingSettings(TypedDict):
    routers: List[ModelRouterEntry]
    tools: List[PluginModelToolEntry]
    policy: Optional[ModelRoutingPolicy]
    tool_models: Dict[str, ModelRoutingToolBinding]
    revision: str
    needs_confirmation: bool
    policy_needs_confirmation: bool
    tool_needs_confirmation: List[str]


class ModelRoutingSettingsRequest(TypedDict):
    if_unchanged: str
    policy: NotRequired[Optional[ModelRoutingPolicy]]
    tool_models: NotRequired[Dict[str, ModelRoutingToolBinding]]
    recipient_confirmation: NotRequired[RecipientConfirmation]


class ModelRoutingSettingsResponse(TypedDict):
    model_routing: ModelRoutingSettings


class ModelRoutingRecipientData(TypedDict):
    scope: Literal["router", "lead", "plugin_tool"]
    role: str
    model: str
    carries: str
    skill: NotRequired[str]
    option: NotRequired[str]


class ModelRoutingRecipient(TypedDict):
    """A model destination and what it receives; server engines carry the identity of RecipientEngine."""

    label: str
    source: str
    sends: List[ModelRoutingRecipientData]
    engine: NotRequired[str]
    ssh_host: NotRequired[str]
    engine_home: NotRequired[str]
    store: NotRequired[str]
    principal: NotRequired[str]


class ModelRoutingRecipientsPreview(TypedDict):
    recipients: List[ModelRoutingRecipient]
    needed: bool
    fingerprint: str


class ModelRoutingSettingsRefusal(TypedDict):
    error: str
    saved: Optional[bool]
    code: NotRequired[str]
    recipients: NotRequired[ModelRoutingRecipientsPreview]


class ModelRoutingResult(TypedDict):
    status: Literal["selected", "default", "unavailable"]
    model: str  # approved opening route, or empty; execution evidence remains separate
    reason: str  # owner detail for this work's own routing decision


class ModelRoutingResultFields(TypedDict, total=False):
    model_routing_result: NotRequired[ModelRoutingResult]


class OwnerChatModelResponse(TypedDict):
    ok: bool
    project_id: str  # '' for the Main chat.
    model_choice: ChatModelChoice
    previous_model_choice: ChatModelChoice
    choice_token: str  # the saved choice as one word: ``ChatInbound.new_work`` names it
    processing_choice: NotRequired[ProcessingTier]
    processing_choice_copied: NotRequired[bool]
    processing_withheld: NotRequired[Literal["fast", "ultrafast"]]
    processing_target: NotRequired[str]
    media_recipients: NotRequired[Dict[str, str]]  # the saved own model's word, as ``GET /api/state`` spells it


class ConfirmedChatUltrafast(TypedDict):
    """What the owner was asked about before the Main chat took Ultrafast: the destination by name, and on an API
    route its connection as shown. A profile is its name: nothing identifies the account signed in to it. Auto
    names no account: it is its source's pool."""

    model: str
    use_local: bool
    account: str  # the subscription profile new work there is pinned to; '' on Auto, an API route or the local model
    connection: NotRequired[str]  # an API route's connection revision, ``<id>#<24 hex>``


class OwnerChatProcessingRequest(TypedDict):
    """The processing tier of new owner work in a room, or with ``scope`` in the Main chat (a body naming neither
    is an older page's write of Main the role: 400, reload). An empty tier is Default; Main the role's own tier is a
    Settings value. The Main chat's Ultrafast is ``confirmed`` for the route its new work runs on now: any other
    model, locality, profile or connection is refused (409 ``settings_changed_elsewhere``), and the saved tier
    answers on that route alone."""

    processing: ProcessingTier
    project_id: NotRequired[str]
    scope: NotRequired[Literal["main_chat"]]  # the Main chat's own tier; never beside project_id
    confirmed: NotRequired[ConfirmedChatUltrafast]
    if_target: NotRequired[str]


class OwnerChatProcessingResponse(TypedDict):
    ok: bool
    project_id: str  # '' for the Main chat.
    processing_choice: ProcessingTier
    previous_processing_choice: ProcessingTier
    processing_withheld: NotRequired[Literal["fast", "ultrafast"]]
    processing_target: NotRequired[str]


class WorkReason(TypedDict):
    """One typed reason: ``code`` is closed per release, ``text`` its English sentence (unknown codes stay raw)."""

    code: str
    text: str
    count: NotRequired[int]
    ids: NotRequired[List[str]]
    since: NotRequired[Any]
    by: NotRequired["PauseAuthor"]
    wake: NotRequired[List["SleepWake"]]
    behind: NotRequired["QueuedBehind"]


class QueuedBehind(TypedDict):
    """The work a ``queued`` reason stands behind (``work_status.queued_reason``): its tree's id, the ``lane``
    (``folder``, with its ``folder`` path; an older wait may carry none) and that work's ``name`` as the list shows
    it."""

    task_id: str
    lane: str
    name: str
    folder: NotRequired[str]


class PauseAuthor(TypedDict):
    """The declared author of a decided Pause (``control_actor.pause_author``): ``owner`` or ``ouroboros``, with the
    words the press recorded (``""`` for a press without words), said verbatim after its head."""

    actor: str
    text: str
    at: Any  # the press time.


class SleepWake(TypedDict):
    """One clause of what a ``sleeping`` reason waits for (``model_sleep.sleep_wake``): a ``kind`` of its own selection,
    with a task's census ``name``, a ``count`` or the chosen instant ``at`` (said in the viewer's clock). A reason's
    clauses are joined by "or", its time last."""

    kind: str  # task_or_writes | tasks_or_writes | task | tasks | all_tasks | runs | service | reviewer | mail | time
    name: NotRequired[str]  # a named task's work name, as the census holds it.
    count: NotRequired[int]
    at: NotRequired[str]


class LastResumeBy(TypedDict):
    """Who asked, as the door bound it (``work_stop.resume_asked``): ``owner``, ``ouroboros``, or ``host`` for the
    host's own start of a Continue whose earlier work settled."""

    actor: str


class LastResume(TypedDict):
    """A held episode's latest refused Resume about the control holding it now (``work_stop.last_resume``): dated
    history beside the reason, never a door or proof that a blocker still exists; the host's refused start is the
    reason of a waiting Continue (``start_refused``)."""

    at: Any  # when it was asked
    by: LastResumeBy
    error: str  # the door's typed refusal
    text: str  # the door's own words after "Resume refused: "


class WorkTail(TypedDict):
    """What still runs beside or after the current episode, said as a second fact, never as the work's word."""

    kind: str  # helper | run | review | model
    state: str  # live | unknown | open (an observed inactive run) | held (a paused helper)
    code: str
    text: str
    count: NotRequired[int]
    ids: NotRequired[List[str]]


class WorkTurn(TypedDict):
    """What waits for the owner: ``question`` (a task waits for the answer), ``open_question`` (a current question
    Main's pill counts while its work goes on, after it ended, or one held by no work at all) or ``action`` (only the
    owner takes it). ``code`` ``delivery_unknown`` marks an ``open_question`` that was answered but whose delivery a
    restart left unknown. In a room's ``turn`` an item a work holds names its ``work_id``; one no work holds has none."""

    kind: str  # question | open_question | action
    work_id: NotRequired[str]  # in a room's turn: the work that holds it
    task_id: str
    quiz_id: NotRequired[str]
    wait_id: NotRequired[str]
    code: NotRequired[str]


# `stop_action_id` is at most 200 characters; a later Stop needs a new one.
class TaskCancelRequest(TypedDict, total=False):
    """Optional body; stop_action_id retries one action, distinct from custody ID.
    Omission preserves legacy ingress without exact-replay assurance."""
    cascade: bool
    stop_policy: str  # "immediate" | "finalize_then_cancel" | "close_expired".
    stop_action_id: str
    close_expired: str  # only with stop_policy="close_expired", no cascade or Stop action id


class WindowPreviewGuideRequest(TypedDict):
    op: Literal["guide"]
    seq: int


class WindowPreviewLocateRequest(TypedDict):
    op: Literal["locate"]
    seq: int
    x: int
    y: int


class WindowPreviewTakeOrClearRequest(TypedDict):
    op: Literal["take", "clear"]


class WindowPreviewVerifyOrGiveRequest(TypedDict):
    op: Literal["verify", "give"]
    hold_generation: int


class WorkControl(TypedDict):
    """An action the named door accepts now, on its exact target."""

    action: str  # stop | stop_earlier | pause | resume | hurry | wrap_up | model | close.
    target: str  # the exact task id the door acts on.
    scope: NotRequired[str]  # single | cascade | work.
    close_expired: NotRequired[str]  # exact park offer, only for close.
    can_wait: NotRequired[bool]  # False when this turn cannot open an owner model wait (only for model).


class WorkEpisode(TypedDict):
    task_id: str
    live: bool


class WorkMemberUsage(TypedDict):
    """What one unfinished helper has spent itself, without its own helpers."""

    cost_presentation: CostPresentation  # scope ``own``: the same carrier and words as every card's
    # Its settled calls' prompt and completion tokens. Absent, never 0, while a session of an outside agent is open or
    # its bill has not come, when a settled call did not report its count, and before its first settled call.
    total_tokens: NotRequired[int]


class WorkMemberState(TypedDict):
    """One task's own activity. Concurrent execution is reported separately in its addressed tails."""

    activity: Literal["working", "queued", "waiting", "paused", "unknown"]
    transition: Literal["none", "finalizing", "pausing"]
    call: Literal["", "preparing", "sending", "thinking", "working"]
    live: bool  # this task executes, independent of its external runs
    release: Literal["self", "owner", "mind", "none"]
    confirmed: bool
    turn: List[WorkTurn]
    because: List[WorkReason]
    tails: List[WorkTail]  # run/review IDs are external run IDs; model IDs are attempt IDs
    mark: str  # the member's own mark, independent of its tails
    queue_attempt: NotRequired[int]  # observed queue ordinal of this member's state, not an executor ordinal
    task_attempt: NotRequired[int]  # its physical attempt, as ``WorkProcessing.task_attempt`` names a root's
    window_previews: NotRequired[Optional[List[str]]]  # local window offers, no right to look; None: the host could not look
    standard_retry: NotRequired[Literal[True]]  # that attempt's provider answered the host's Standard resend
    last_resume: NotRequired[LastResume]
    returns_on: NotRequired[str]  # when this task, stopped by the monthly limit, goes on by itself; past: it is due
    close_expired: NotRequired[WorkControl]
    # A helper's own row on its task's card; a root's are its ``active_chat_activities`` row's. Absent: nothing said yet
    # in this attempt, a retry whose start is not known, or a member this read cannot confirm.
    last_line: NotRequired[str]  # its newest words, or those of the run it watches: at most 240 characters
    last_line_at: NotRequired[str]
    started_at: NotRequired[float]  # when its running attempt began, epoch seconds; absent while no worker holds it
    # Also a helper's only: what its own card may offer (wrap_up, stop), said while this read confirms it, and what it
    # has spent, absent when the ledger could not be read. An ended helper is no member: its stored result has both.
    controls: NotRequired[List[WorkControl]]
    usage: NotRequired[WorkMemberUsage]


class WorkMembers(TypedDict):
    ids: List[str]  # every member task id (episode roots and helpers): a card of another id re-reads the state.
    states: NotRequired[Dict[str, WorkMemberState]]  # keyed by the exact member task id.


class WorkFocus(TypedDict):
    text: str
    at: Any


class Work(WorkLeadFields, ModelRoutingResultFields):
    """One request with its Continue episodes and live members."""

    work_id: str
    room: Any
    name: str
    kind: str  # direct | task.
    project_id: str
    episode: WorkEpisode
    activity: str  # working | queued | waiting | paused | unknown.
    transition: str  # none | finalizing | pausing.
    call: str  # preparing | sending | thinking | working, when every working member agrees.
    because: List[WorkReason]  # the current episode's own reason (or, once it ended, nothing).
    tails: List[WorkTail]
    live: bool  # something of the work actually executes now.
    turn: List[WorkTurn]
    release: str  # self | owner | mind | none.
    members: WorkMembers
    controls: List[WorkControl]
    since: Any
    confirmed: bool
    mark: str  # moving | still | pause | ring | none (docs/DESIGN.md "Status marks").
    stop: NotRequired[Dict[str, Any]]  # current stop and any independent member stop.
    refusal: NotRequired[Dict[str, Any]]  # the continuation's last refusal, rechecked by Resume.
    last_resume: NotRequired[LastResume]  # also on each held member's state
    outcome: NotRequired[str]
    focus: NotRequired[WorkFocus]
    gaps: NotRequired[List[Dict[str, Any]]]
    client_message_id: NotRequired[str]
    place_turn: NotRequired[bool]  # a correspondent's Presence turn: Telegram's owner list leaves it out
    convertible_to_project: NotRequired[bool]  # server truth for Main's 1-click Turn into project & row menu
    unbound_start: NotRequired[bool]  # a work listed for another reason also holds an accepted delegate start no
    # engine run answers yet: its Stop does not reach that start. The sweep asks the engine to cancel a run it later
    # binds to it when its starter was cancelled, else that run holds again what accepted it or is listed with Stop
    # (#3428). Said only when true.


class RoomStatus(TypedDict):
    """One room's status from its works: the most active work speaks; ``amber`` while something waits for the owner.
    ``turn`` holds its works' items (with ``work_id``) and the room's own current questions no work holds (without):
    a room at rest can be the owner's turn."""

    activity: str  # working | queued | waiting | paused | idle | unknown.
    transition: str
    call: str
    turn: List[Dict[str, Any]]
    amber: bool
    mark: str  # moving | still | pause | ring | none.
    confirmed: bool
    works: List[str]
    deadline_expired: NotRequired[bool]


class WorkSummary(TypedDict):
    counts: Dict[str, int]
    turn: int  # what waits for the owner: each work with a turn, and each standalone question no counted work carries
    confirmed: bool


class PanicRecoveryMember(TypedDict):
    """One saved queue member with an opaque hold identity for explicit owner selection."""

    task_id: str
    task_name: str
    panic_hold_id: str
    close_expired: NotRequired[WorkControl]
    project_id: NotRequired[str]
    chat_id: NotRequired[int]
    root_task_id: NotRequired[str]


class StateMaps(TypedDict):
    """The complete placement maps on the default state read. A null reservation list is unknown.
    task_bindings maps task ids to {project_id, chat_id}, null only on a matching bindings_since.
    Names come from the census or Projects. An empty revision means the read failed."""

    project_chat_ids: Optional[list]
    task_bindings: Optional[dict]
    task_bindings_revision: str
    task_bindings_unchanged: bool


class StateResolveRequest(TypedDict, total=False):
    """Up to 200 exact task and chat ids in total, before deduplication."""

    task_ids: List[str]
    chat_ids: List[int]


class TaskProjectAddress(TypedDict):
    project_id: str
    chat_id: int


class StateTaskAddress(TypedDict):
    """The requested task's own explicit binding (null if unbound) and last proven admitted
    episode, possibly itself. A gap in the Continue chain leaves latest_task_id null."""

    binding: Optional[TaskProjectAddress]
    latest_task_id: Optional[str]
    next_task_id: NotRequired[str]  # first link when the last proved episode differs from this task


class StateResolveResponse(TypedDict):
    """One entry for each requested id. A task maps to StateTaskAddress or null, a decimal chat id
    to a boolean (reserved by a Project, including tombstones) or null. A null entry is unknown.
    Only a non-null placement_revision can be compared with compact state in the same profile."""

    profile_scope: NotRequired[str]
    placement_revision: Optional[str]
    tasks: Dict[str, Optional[StateTaskAddress]]
    chats: Dict[str, Optional[bool]]


class WorkStateFields(TypedDict):
    """Work, decisions and recovery facts common to both views of GET /api/state."""

    works: List[Work]
    model_routing: ModelRoutingSettings  # owner settings projection, including the catalog when no policy is saved
    rooms: Dict[str, RoomStatus]  # keyed by chat_id
    work_summary: WorkSummary  # the tray's one line.
    works_complete: bool  # false: a source was unreadable; keep what was seen, never read it as empty.
    works_gaps: List[Dict[str, Any]]  # typed gaps of the work projection.
    current_questions: NotRequired[List[Dict[str, Any]]]  # Main and Project questions by identity across history windows
    current_questions_complete: NotRequired[bool]  # False retains previously observed questions its gaps name.
    current_questions_gaps: NotRequired[List[Dict[str, Any]]]  # reason and known task_id or quiz_id, no read-side repair
    main_attention: NotRequired[List[Dict[str, Any]]]  # live human recovery owners, including children; census stays root-only
    main_attention_complete: NotRequired[bool]  # False retains previously observed actions.
    main_attention_gaps: NotRequired[List[Dict[str, Any]]]  # Typed gaps in current action evidence.
    panic_recovery: NotRequired[List[PanicRecoveryMember]]  # global pending members, not Main's attention filter
    panic_recovery_complete: NotRequired[bool]  # complete post-readiness census with custody of the saved queue; false or absent: do not offer to return all work
    # Why the census is not complete, null when it is: "not_ready" (tasks starting), "read_failed" (a census sub-read,
    # a hold without a durable identity, or the saved queue could not be read or restored) before "queue_unowned" (the
    # saved queue is not in this process's custody: nothing is known about it). Absent (an older host) or unknown: the
    # flag alone decides.
    panic_recovery_reason: NotRequired[Optional[Literal["not_ready", "read_failed", "queue_unowned"]]]
