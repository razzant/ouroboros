"""Connected computers' HTTP envelopes (``gateway/engine_connections.py``, ``remote_engines``): saved remote
engines and this installation's observation of each, remote sessions and their Panic lines, Check, the test session,
install, Disconnect, a trusted engine's silent period, an engine's catalog and an update's effect on connected
computers. Descriptive TypedDicts published via ``GET /api/contract``. Never an engine's token."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:  # Python 3.11+
    from typing import Literal, NotRequired, Required, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import Literal, NotRequired, Required, TypedDict  # type: ignore[assignment]


class EngineConnectionObservation(TypedDict, total=False):
    """This installation's last observation of one saved remote engine; never the engine's token."""

    state: Required[str]  # unknown | connecting | connected | offline | needs_interaction | failed | removed
    at: str
    code: str
    message: str
    reason: str
    engine_version: str
    store: str
    connected_at: str
    transport_uid: Optional[int]
    engine_owner_uid: Optional[int]
    sessions: str  # connected only: fit | refused (the last Check of this store) | unchecked


class EngineOwedStops(TypedDict):
    """Stops this installation's Emergency Stop still owes on one engine, until each is read back stopped."""

    runs: int
    starts: int


class EngineConnectionRow(TypedDict):
    """One saved ``OUROBOROS_ENGINE_CONNECTIONS`` row with its defaults, observation and owed stops (``None`` when
    custody could not be read). A connection no longer saved that Emergency Stop still owes a stop on is listed too,
    ``removed`` (observation ``removed``, empty fields: no row says them now)."""

    name: str
    label: str
    ssh_host: str
    engine_home: str
    remote_root: str
    workspaces: List[str]
    enabled: bool  # "Accepts new sessions"
    trusted: bool  # the owner's consent to send this installation's context there
    observation: EngineConnectionObservation
    owed_stops: Optional[EngineOwedStops]
    removed: NotRequired[bool]


class RemoteFileWaiting(TypedDict):
    """A file a remote session's host copy still holds (too large, or no room here), named with its size."""

    path: str  # "": this Mac's hold record could not name it (an accounting gap, never a file to offer)
    bytes: Optional[int]  # null: its size is not known
    reason: str


class RemoteSent(TypedDict):
    """What this Mac sent for a remote session when it was staged (its card's Sent)."""

    files: int  # files of the folder's copy
    bytes: int
    inputs: int  # attached inputs and references
    instructions_bytes: int  # the task's instructions with the memory they carry
    at: float


class RemoteReturned(TypedDict):
    """What came home from the session's host copy (its card's Still to come, once it returned), or, ``unlisted``,
    how its return settled with nothing delivered."""

    # Delivered: applied | already_applied | no_changes | outputs_returned (full receipt still owed) | returned (a
    # No-folder room's folder copy: its results came home as files, never applied; ``RemoteReturn.settle``).
    # Settled with nothing delivered: unlisted (a folder copy whose list of changed files never came back, once
    # nothing of it waits; ``delegate_folder_results._unlisted``), its changed and evidence counts and ``at`` null
    state: str
    changed_files: Optional[int]
    ignored: Optional[int]
    evidence_files: Optional[int]
    at: Optional[float]  # an observed delivery time, never a verification time; null if never recorded
    # unlisted only: released (the owner let its files go) | unavailable (its engine no longer held that list, so its
    # files could not be fetched) | ended (the run ended without success and made no list: no file work product);
    # absent from a delivered receipt and from any receipt kept before it
    outcome: NotRequired[Literal["released", "unavailable", "ended"]]


class RemoteEnforcement(TypedDict):
    """The engine's own report of a deadline's stop (run-deadline/1 ``enforcement``)."""

    result: str  # confirmed | unresolved
    reason: str


class RemotePolicyChange(TypedDict):
    """A press awaiting confirmation or left unresolved. ``unconfirmed`` can still apply at renewal, even if
    the first attempt never reached the engine. ``not_applied`` gives a definitive reason in ``code``; ``unknown``
    means the deadline moved on before confirmation. A confirmed choice becomes ``policy`` and clears the press."""

    policy: str
    finish_until: Optional[float]
    state: str
    code: str
    at: float


class RemotePermissionView(TypedDict):
    """The permission record's view (``remote_deadline.view``): ``policy`` is the effective policy;
    ``ends_at`` is "stops no later than" in this Mac's epoch seconds, null until the engine confirmed a deadline and
    while a set that may have moved it is unsettled ("not confirmed yet")."""

    computer: str
    policy: Literal["stop", "finish_until"]
    finish_until: Optional[float]
    record_revision: Optional[int]  # local permission record order, null before first versioned write
    period_sec: int  # the silent period captured when it started (remote_session_policy)
    bound_at: Optional[float]  # the absolute limit recorded here (UTC epoch seconds); null: none recorded
    deadline_origin: str  # whose deadline its engine reports: own | successor | inherited | "" (unknown)
    ends_at: Optional[float]
    boundary: str  # what its engine last declared a deadline stops: cgroup (its control group) | marker | "" (none)
    change: Optional[RemotePolicyChange]
    pending_change: NotRequired[Optional[RemotePolicyChange]]  # a distinct earlier press whose command may still land
    confirmed: bool
    ended: str  # "" while it runs; the engine's word once it ended (expired, interrupted, completed ...) or the code
    # of a start it accepted nothing for (run_deadline_passed ...)
    deadline_state: str  # armed | enforcing | expired | closed | unknown; "" before the engine said one
    deadline_word: str  # the word an unknown state came as
    # deadline (a run's own failure names it) | deadline_before_run (no run was bound) | deadline_queued (in its queue:
    # nothing ran) | deadline_ended (no stage proven; also an earlier record's deadline_before_start) | ""
    end_cause: str
    enforcement: Optional[RemoteEnforcement]  # null until the engine reported its stop
    unreachable_since: Optional[float]
    refused_code: str  # a renewal its engine did not accept, by a code this Mac has no rule for; "" otherwise
    engine_not_running: bool
    stop_owed: bool  # Emergency Stop owes its stop: an intent recorded here, never a delivered stop
    stop_requested: bool  # the owner's Stop of it was asked here: an intent too, until its engine says it ended
    started_by: str  # the installation that started it
    sent: Optional[RemoteSent]  # null: not recorded (a session staged before this was kept)
    returned: Optional[RemoteReturned]  # null: no readable delivery receipt
    state: str


class RemoteSessionFacts(RemotePermissionView):
    """One listed remote session: its permission plus the listing's identity and waiting files."""

    invocation_id: str
    run_id: str
    started_here: bool  # this installation started it
    files_waiting: List[RemoteFileWaiting]


class RemotePanicLine(TypedDict):
    """The Panic screen per computer: sessions whose stop is not confirmed, those allowed to finish on their own,
    and the latest promised end, null when any of them has none (``ends_unknown``)."""

    computer: str
    unconfirmed: int
    finishing: int
    latest_end: Optional[float]
    ends_unknown: int


class _RemoteRunIdentity(TypedDict):
    run_id: str
    computer: str  # local | named computer | "" (unknown)


class RemoteRunPlace(_RemoteRunIdentity, total=False):
    """An asked run's custody projection, not permission to control it."""

    invocation_id: str  # present with returned when custody binds the remote capture
    returned: Optional[RemoteReturned]


class EngineConnectionsResponse(TypedDict):
    """``GET /api/engine-connections``: no host is contacted."""

    connections: List[EngineConnectionRow]
    stop_ledger_read: bool  # false: the stops Emergency Stop owes were not read, so this answer settles none of them
    sessions: List[RemoteSessionFacts]
    panic: List[RemotePanicLine]
    places: List[RemoteRunPlace]  # one per asked run (``runs``), its session (an ended one's too) in ``sessions``
    this_computer: str  # this computer's own name (``remote_identity.this_computer_name``)


class RemotePermissionResponse(TypedDict, total=False):
    """``POST /api/remote-sessions/{invocation}/permission``: the engine's answer to the owner's choice."""

    # set | terminal | enforcing | unknown | record_unavailable | stopping | conflict | unconfirmed | refused | unreachable
    # | moved (sent; whether it applied is not known) | pending (an earlier set may land yet) | unbound | clock_unknown
    # | inherited | record_busy (registration or a later write was busy; outcome alone cannot prove non-delivery)
    outcome: Required[str]
    view: RemotePermissionView
    code: str
    message: str


class RemoteImpactEngine(TypedDict):
    """The same target's effect on this computer's own Claudexor (``update_impact.engine_impact``): the pin rule's
    transition (``engine_pin_policy``) and the lines it says, empty for an unchanged or forward pin; never a refusal."""

    target: Optional[Dict[str, str]]  # the target's pin (version, build_sha); null when it pins none or is unreadable
    serving: Optional[Dict[str, str]]  # the engine's own handshake; null when it did not answer or is not provisioned
    action: str  # keep | replace | unknown
    direction: str  # unchanged | backward | forward | same_release | unordered | unknown
    data_direction: str  # forward_only
    source_sha: str
    error: str  # what could not be read, "" when nothing failed
    lines: List[str]  # the rule's sentence, or that the effect could not be checked; empty when nothing changes


class RemoteImpactRecords(TypedDict):
    """What the same target cannot read of this install's saved calls (``update_impact.records_impact``)."""

    lines: List[str]  # one sentence, or that it could not be checked; empty when that version reads them all


class RemoteImpactResponse(TypedDict):
    """``GET /api/update/remote-impact``: what a code change to ``target`` does to connected computers (``supported``,
    ``lines``), what that version cannot read of the saved calls (``records``) and, asked with ``engine=1`` (Restore's
    dialog), to this computer's own engine (``engine``)."""

    target: str
    supported: bool
    lines: List[str]
    records: RemoteImpactRecords
    engine: NotRequired[RemoteImpactEngine]


class SshHostsResponse(TypedDict):
    """``GET /api/engine-connections/ssh-hosts``: concrete Host aliases of ~/.ssh/config, nothing contacted."""

    hosts: List[str]


class RemoteCopyReleaseResponse(TypedDict):
    released: int


class EngineConnectionCheckResponse(TypedDict, total=False):
    """``POST /api/engine-connections/{name}/check``: the saved row proven through its tunnel, or its typed refusal."""

    name: Required[str]
    ok: Required[bool]
    code: str
    message: str
    engine_version: str
    store: str
    user_mismatch: bool
    harnesses: List[str]
    model_sources: List[str]
    deadline: bool  # it declares run-deadline/1 with a valid stop grace: it may take remote sessions
    stop_grace_sec: Optional[int]
    deadline_code: str  # "" when it may; else why not (remote_deadline.deadline_problem)
    deadline_message: str
    deadline_boundary: str  # what stops at a deadline there: "cgroup" or "marker"; "" when it keeps none
    target: "SshTarget"  # who and where it is reached as (the trust step and an empty server's Install name it)


class EngineTestSessionResponse(TypedDict, total=False):
    """``POST /api/engine-connections/{name}/test-session``: one tiny read-only session there, its answer or why
    there is none (it spends that account's quota)."""

    name: Required[str]
    harness: Required[str]
    ok: Required[bool]
    state: str
    answer: str
    seconds: float
    code: str
    message: str
    host_copy: str  # its copy on the host: removed | kept | none (no POST left)
    host_copy_path: str  # where a kept one stays


class SshTarget(TypedDict):
    """The login and computer name the engine's own SSH session reached, read through it (``remote_ssh``)."""

    user: str
    hostname: str
    principal: str  # the verified host key and login uid (remote_ssh.principal), bound with the store by trust


class EnginePreflightResponse(TypedDict, total=False):
    """``POST /api/engine-connections/{name}/preflight``: Claudexor's own read of an install there
    (``claudexor remote preflight --json``; files only, nothing is started): ``empty`` with the server and its host
    keys, the install and the ``digest`` an install names; ``installed`` (an ordinary connection; whether its engine
    runs is the check's); ``blocked`` with its ``problem``. After an install whose outcome was unknown,
    ``after_unknown`` and ``read_back`` say what this read shows of it, a failed read included."""

    name: Required[str]
    ok: Required[bool]
    state: str  # empty | installed | blocked | unknown
    destination: str  # the saved SSH destination it was read through
    server: Dict[str, Any]  # hostname, user, uid, home, target, hostKeys ([{type, fingerprint}], never a raw key)
    install: Dict[str, Any]  # version, buildSha, archiveSha256, root (<home>/.claudexor/remote), sudo (always false)
    runtime: Dict[str, Any]  # version, buildSha, protocolMajor, target, pointer
    digest: str  # Claudexor's digest of this preflight; only an install naming it may run
    after_unknown: bool  # an earlier install's outcome was unknown; this is its read-back, a failed one included
    after_activated: bool  # Claudexor had said that install activated its runtime (a separate known fact)
    # completed: exactly its context.server and context.runtime, pointer included | absent: nothing installed now, it
    # may be chosen again | unproven: anything else (a version or an address alone) | unread: this read failed
    read_back: str
    problem: Dict[str, str]
    code: str  # engine_install_unavailable: this Mac's Claudexor offers no install yet
    message: str


class EngineInstallResponse(TypedDict, total=False):
    """``POST /api/engine-connections/{name}/install``: Claudexor's own install on an empty server after the owner's
    explicit press for the preflight shown, then the engine checked again (attach-only: installed is not running,
    signed in or trusted; Claudexor starts no engine). ``preflight_changed``: check again and choose again;
    ``install_outcome_unknown``: only check again, never install again (the preflight's ``read_back`` says what a read
    shows of it); ``install_in_progress``: one is already running."""

    name: Required[str]
    ok: Required[bool]
    outcome: str  # installed
    destination: str
    server: Dict[str, Any]  # as the preflight's: host keys by type and fingerprint
    runtime: Dict[str, Any]  # version, buildSha, protocolMajor, target, pointer
    code: str  # install_outcome_unknown | preflight_changed | install_in_progress | install_failed | ...
    message: str
    # what Claudexor proved: activated (true or false; absent: not known) and step (install | verify)
    context: Dict[str, Any]
    check: Dict[str, Any]


class EngineConnectionDisconnectResponse(TypedDict):
    """``POST /api/engine-connections/{name}/disconnect``: this installation's forward only. ``closed`` is true when
    it was stopped, false when none was running and null when its stop could not be confirmed."""

    name: str
    closed: Optional[bool]


class EngineCatalogModel(TypedDict):
    id: str
    label: str
    value: str  # the stored route, ``claudexor@<engine>::<source>=<model>``


class EngineCatalogTierAccount(TypedDict):
    profile_id: str
    fingerprint: str
    modes: Dict[str, List[str]]  # positive model-specific tiers only; an omitted entry is unknown


class EngineCatalogSource(TypedDict):
    id: str
    label: str
    credentialHarness: str
    models: List[EngineCatalogModel]
    processingPreferences: NotRequired[List[str]]
    account_tiers: NotRequired[List[EngineCatalogTierAccount]]


class EngineCatalogAccount(TypedDict):
    harness_id: str
    profile_id: str
    label: str
    enabled: bool
    verification: str
    availability: str
    credential_kind: NotRequired[str]  # as that engine names it; absent where it names none
    location_refused: NotRequired[bool]  # only true: that engine types Google refusing this Antigravity account (#793)


class EngineCatalogError(TypedDict):
    source: str
    code: str
    message: str


class EngineConnectionCatalogResponse(TypedDict, total=False):
    """``GET /api/engine-connections/{name}/catalog``: what a connected engine serves (an engine not connected is
    ``offline``, never empty), with that engine's own accounts or why they are unknown."""

    name: Required[str]
    state: Required[str]  # connected | offline | unavailable
    code: str
    message: str
    sources: List[EngineCatalogSource]
    harnesses: List[str]
    errors: List[EngineCatalogError]
    accounts_state: str  # ok | unread
    accounts_code: str
    accounts: List[EngineCatalogAccount]
    store_id: str  # handshake observation of this trusted engine, never the installation's owned-store id


class EngineTestSessionRequest(TypedDict):
    """One read-only test with the chosen agent; trust applies to the store and SSH principal the shown Check proved."""

    harness: str
    trusted: Literal[True]
    store: str
    principal: str


class EngineInstallRequest(TypedDict):
    """Explicit Install for the previously displayed preflight."""

    confirm: Literal[True]
    digest: str


class RemotePermissionRequest(TypedDict):
    """Permission for one running remote session; finish_until names a deadline in epoch seconds."""

    policy: Literal["stop", "finish_until"]
    finish_until: NotRequired[Optional[float]]


class EngineSilentPeriodRequest(TypedDict):
    """The silent period of new sessions on one trusted engine: 900 (the default), 3600, 7200 or 14400 seconds.
    ``if_unchanged`` holds the read tokens of OUROBOROS_ENGINE_CONNECTIONS, OUROBOROS_ENGINE_TRUST and
    OUROBOROS_ENGINE_SILENT_PERIODS, all three; the choice binds to the subject trusted when it is saved."""

    period_sec: int
    if_unchanged: Dict[str, str]


class EngineSilentPeriodResponse(TypedDict):
    """Saved: the period new sessions on that engine get while it stays trusted with the same subject."""

    period_sec: int


__all__ = [
    "EngineTestSessionRequest",
    "EngineInstallRequest",
    "RemotePermissionRequest",
    "EngineSilentPeriodRequest",
    "EngineSilentPeriodResponse",
    "EngineConnectionObservation",
    "EngineOwedStops",
    "EngineConnectionRow",
    "RemoteFileWaiting",
    "RemoteSent",
    "RemoteReturned",
    "RemoteEnforcement",
    "RemotePolicyChange",
    "RemotePermissionView",
    "RemoteSessionFacts",
    "RemotePanicLine",
    "RemoteRunPlace",
    "EngineConnectionsResponse",
    "RemotePermissionResponse",
    "RemoteImpactEngine",
    "RemoteImpactRecords",
    "RemoteImpactResponse",
    "SshHostsResponse",
    "RemoteCopyReleaseResponse",
    "EngineConnectionCheckResponse",
    "EngineInstallResponse",
    "EnginePreflightResponse",
    "EngineTestSessionResponse",
    "SshTarget",
    "EngineConnectionDisconnectResponse",
    "EngineCatalogModel",
    "EngineCatalogSource",
    "EngineCatalogAccount",
    "EngineCatalogError",
    "EngineConnectionCatalogResponse",
]
