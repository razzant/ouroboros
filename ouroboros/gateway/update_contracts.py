"""Core update flow envelopes: ``/api/update/preflight``, ``/api/update/apply`` (and the rollback
refusal that shares its error shape), ``/api/update/description`` and the two update WS frames;
re-exported by ``gateway/contracts.py``."""

from typing import Any, Dict, List, Optional

try:  # Python 3.11+
    from typing import Literal, NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import Literal, NotRequired, TypedDict  # type: ignore[assignment]


class DuplicateLocalCommit(TypedDict):
    """A local commit the official history may already hold: a lead, no proof that the official version still has it."""

    sha: str
    subject: str  # the commit's own title, untrusted text; a long one is cut
    kind: Literal["patch", "subject_time"]  # Git finds a matching patch, or only the title and author time match
    official_sha: NotRequired[str]  # the one official commit with that title and time, no proof of a matching patch


class DuplicateLocalCommits(TypedDict):
    """Both histories of a conflicting update compared. Advice: no strategy or refusal depends on it."""

    scan: Literal["ok", "partial", "unavailable"]  # only after ok do empty matches mean that none was found
    matches: List[DuplicateLocalCommit]
    omitted: NotRequired[int]  # matches found but not listed


class UpdateMergePlan(TypedDict, total=False):
    """Exact, channel-bound merge plan shared by preflight and apply responses."""

    available: bool
    auto_mergeable: bool
    kind: Literal["clean", "conflicting", "current", "unavailable", "unknown"]
    error: str
    reason: str
    remote: str
    remote_branch: str
    target_ref: str
    update_channel: str
    current_branch: str
    base_sha: str
    target_sha: str
    local_dirty_count: int
    local_snapshot: str
    merge_commit: str
    code_conflict_paths: List[str]
    doc_conflict_paths: List[str]
    hot_code_paths: List[str]
    recommended_strategy: Literal["auto_merge", "assisted"]
    duplicate_local_commits: DuplicateLocalCommits  # only in the preflight of a conflicting update


class UpdatePreflightRequest(TypedDict, total=False):
    """POST /api/update/preflight has an intentionally empty JSON body."""


class UpdatePreflightResponse(TypedDict):
    merge_plan: UpdateMergePlan
    effects: NotRequired[Dict[str, Any]]  # target-bound engine transition, active_work and interpreter facts
    letter: NotRequired[Optional[Dict[str, Any]]]  # exact prose, state:none if unwritten; absent/null is unknown
    qualification: NotRequired[Optional[Dict[str, Any]]]  # declared/observed checks of exactly these pins


class UpdateApplyRequest(TypedDict):
    strategy: Literal["auto_merge", "assisted", "manual", "replace"]
    expected_base_sha: NotRequired[str]
    expected_target_sha: NotRequired[str]
    confirm_recovery: NotRequired[bool]


class UpdateApplySuccessResponse(TypedDict):
    status: Literal["ok", "restart_required", "assisted_started", "manual"]
    restarting: NotRequired[bool]
    strategy: NotRequired[Literal["auto_merge", "assisted", "manual", "replace"]]
    task_id: NotRequired[str]
    merge_plan: NotRequired[UpdateMergePlan]
    error: NotRequired[str]
    keep_branch: NotRequired[str]


class ActiveWriter(TypedDict):
    """A turn still registered at the drain deadline. The dictionary key is its activity id."""

    kind: Literal["direct_chat", "presence", "unknown"]
    chat_id: NotRequired[int]
    executor: NotRequired[Literal["inline_call", "inline_degraded"]]


class UpdateApplyErrorResponse(TypedDict):
    error: str
    outcome: NotRequired[Literal["not_applied", "rolled_back"]]
    index_lock: NotRequired[Dict[str, Any]]  # effective path, exists, inode and size; never ownership
    reason: NotRequired[str]
    abandoned: NotRequired[bool]
    status: NotRequired[Dict[str, Any]]  # preparation observations, not the success discriminator
    update_intent: NotRequired[Dict[str, Any]]
    rescue: NotRequired[Dict[str, Any]]
    rescue_path: NotRequired[str]  # Local snapshot location; its copy may be incomplete if the update was refused.
    keep_branch: NotRequired[str]
    blockers: NotRequired[List[str]]
    active_writers: NotRequired[Dict[str, ActiveWriter]]
    rolled_back: NotRequired[bool]
    rollback: NotRequired[str]
    restart_required: NotRequired[bool]
    merge_plan: NotRequired[UpdateMergePlan]
    smoke: NotRequired[Dict[str, Any]]
    # Stash-first prologue disclosures (additive): how the owner's stashed work
    # was unwound on an aborted update. The wave numbers rode the retired
    # wave-floor refusal (#1487 removed it); the optional keys stay in the shape.
    stash_note: NotRequired[str]
    estimated_wave_usd: NotRequired[Optional[float]]
    remaining_usd: NotRequired[Optional[float]]


class UpdateDescriptionRequest(TypedDict):
    """The owner's Write/Rewrite of one exact range; Check and describe (``latest``, no range: the server checks
    first and asks for the range that check finds); or Describe this update (``offer``: the update the page shows,
    all four nonempty string key fields, distinct full SHAs, asked without fetching while still the last checked offer)."""
    mode: Literal["write", "rewrite", "latest", "offer"]
    base_sha: NotRequired[str]  # write/rewrite/offer only
    target_sha: NotRequired[str]  # write/rewrite/offer only
    update_channel: NotRequired[str]  # offer only
    target_ref: NotRequired[str]  # offer only


class UpdateDescriptionResponse(TypedDict):
    """One ordinary Main task was admitted; its status rides ``letter.request`` in the update status."""
    status: Literal["queued"]
    task_id: str
    key: Dict[str, Any]  # {base_sha, target_sha, update_channel, target_ref}


class UpdateDescriptionLatestResponse(TypedDict):
    """``latest``: ``queued`` admitted one task (``task_id``, ``key``); ``writing`` found a requested task that can
    still save (``task_id`` and its own ``key``, which may be older than ``checked_key``); ``current`` found a saved
    text of exactly ``checked_key``; ``no_update`` found none on offer; ``check_failed`` did not complete. ``offer``
    answers the first three for the offer it named, and ``update`` is then a passive read."""
    status: Literal["queued", "writing", "current", "no_update", "check_failed"]
    update: Dict[str, Any]  # that check's UpdateStatusResponse; a request it admitted shows in the next status read
    checked_key: Optional[Dict[str, Any]]  # the range this check found on offer
    task_id: NotRequired[str]
    key: NotRequired[Dict[str, Any]]
    replaces_revision: NotRequired[int]  # an unsaved writer admitted to replace this exact earlier text


class UpdateDescriptionErrorResponse(TypedDict):
    """400 malformed; 409 a request still running (``task_id``, ``task_status``), a range nobody
    offered (``legal_ranges``), for ``latest`` an update whose exact range is unknown
    (``reason: range_unavailable``) or, for ``offer``, an offer that is no longer the last check's
    (``reason: offer_changed``); 503 an unconfirmed offer (``offer_unavailable``), a busy record (``record_busy``), or the task not
    admitted (``reason``), each establishing that nothing new was admitted, except
    ``task_status_unknown`` (``task_id``, ``task_status: unknown``): a second writer refused while the
    earlier one's status is unread, or, with ``admission_outcome: unconfirmed``, this press's own writer,
    recorded in ``letter.request`` but not confirmed accepted; neither is replayed. Any other failure (a
    500, a gateway's answer, none at all) leaves the outcome unknown."""
    error: str
    # Only when the refused ``latest`` press's own check was not saved: that fact, and what the check found.
    check_saved: NotRequired[bool]
    update_channel: NotRequired[str]  # the channel that check read
    available: NotRequired[bool]
    latest_version: NotRequired[str]
    latest_short_sha: NotRequired[str]
    task_id: NotRequired[str]
    task_status: NotRequired[str]
    admission_outcome: NotRequired[str]  # ``unconfirmed`` only: this press's own writer, its acceptance unknown
    legal_ranges: NotRequired[List[Dict[str, Any]]]
    reason: NotRequired[str]


class UpdateProgressChangedOutbound(TypedDict):
    """Invalidation only; never proof that boot finalization completed."""
    type: Literal["update_progress_changed"]


class UpdateStatusReadyOutbound(TypedDict):
    type: Literal["update_status_ready"]
    available: bool
    check_ok: Optional[bool]


__all__ = [
    "DuplicateLocalCommit", "DuplicateLocalCommits",
    "UpdateMergePlan", "UpdatePreflightRequest", "UpdatePreflightResponse", "UpdateApplyRequest",
    "UpdateApplySuccessResponse", "UpdateApplyErrorResponse", "UpdateDescriptionRequest", "UpdateDescriptionResponse",
    "UpdateDescriptionLatestResponse", "UpdateDescriptionErrorResponse", "UpdateProgressChangedOutbound",
    "UpdateStatusReadyOutbound",
]
