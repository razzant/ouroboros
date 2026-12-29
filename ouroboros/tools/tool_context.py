"""Concrete per-task context shared by tool handlers and the registry facade.

The facade re-exports these definitions so existing imports and monkeypatch
targets retain the same bindings.
"""

from __future__ import annotations

import functools
import inspect
import pathlib
import weakref

from dataclasses import dataclass, field, fields

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation-only imports (inert at runtime)
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.llm_claudexor import ModelTurnState
    from ouroboros.serving_preferences import WorkRouteOptions
    from typing import Any
    from typing import Callable
    from typing import Dict
    from typing import List
    from typing import Optional


def _registry():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time.
    """
    from ouroboros.tools import registry

    return registry


@dataclass
class BrowserState:
    """Per-task Playwright lifecycle state."""

    pw_instance: Any = None
    browser: Any = None
    page: Any = None
    last_screenshot_b64: Optional[str] = None


@dataclass
class _TaskReviews:
    """Exact rejoin addresses and notifications survive a call, never a new task attempt."""

    settled: dict = field(default_factory=dict)
    invocations: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)


def _review_table(name: str) -> property:
    """A replacement table must reach both the author and the outstanding reviews."""
    def read(ctx):
        return getattr(ctx._task_reviews, name)

    def replace(ctx, value):
        setattr(ctx._task_reviews, name, value)

    return property(read, replace)


@dataclass
class ToolContext:
    """Tool execution context passed from the agent."""

    repo_dir: pathlib.Path
    drive_root: pathlib.Path
    branch_dev: str = "ouroboros"
    system_repo_dir: Optional[pathlib.Path] = None
    # Set only while a body candidate is bound (``body_candidate.bind``): the checkout
    # the server actually runs, when ``repo_dir``/``system_repo_dir`` name the candidate.
    serving_repo_dir: Optional[pathlib.Path] = None
    workspace_root: Optional[pathlib.Path] = None
    workspace_mode: str = ""
    memory_mode: str = ""
    budget_drive_root: str = ""
    # Per-project facts scope (Phase 3b): when set, knowledge reads/writes target
    # the per-project store under the canonical data dir instead of memory/knowledge.
    project_id: str = ""
    task_metadata: Dict[str, Any] = field(default_factory=dict)
    # The latest owner message this turn actually DRAINED from its mailbox
    # (``{"msg_id", "client_message_id", "text", "ts"}``), stamped by the loop's
    # drain seam; ``None`` while the turn still acts only on the message that
    # started it.
    last_owner_delivery: Optional[Dict[str, Any]] = None
    # This turn's own routing acts whose wait ended unconfirmed (``{action,
    # client_message_id, routing_token, target}``): later acting rounds read their
    # exact receipts and report an outcome once it is recorded.
    unconfirmed_routing_acts: List[Dict[str, str]] = field(default_factory=list)
    executor_ref: Dict[str, Any] = field(default_factory=dict)
    pending_events: List[Dict[str, Any]] = field(default_factory=list)
    current_chat_id: Optional[int] = None
    current_task_type: Optional[str] = None
    pending_restart_reason: Optional[str] = None
    pending_restart_request: Optional[Dict[str, Any]] = None
    last_push_succeeded: bool = False
    last_reviewed_commit_sha: str = ""
    # A tool is promised one text and no answer (``contracts.tool_context``). The host's own
    # callers may add keyword facts (``narration=True`` relays the model's own words) and read
    # False: nothing was taken (``delegate_progress._hand_over`` keeps that frame pending).
    # An unbound context swallows the facts the same way; None is the legacy acceptance.
    emit_progress_fn: Callable[..., Optional[bool]] = field(default=lambda _text, **_kw: None)

    # LLM-driven model/effort switch.
    active_model_override: Optional[str] = None
    active_effort_override: Optional[str] = None
    active_use_local_override: Optional[bool] = None
    task_model_override: Optional[str] = None
    task_use_local_override: Optional[bool] = None
    # CW2 (v6.34.0): the loop publishes the effective context mode each round so
    # switch_model can refuse switching to a sub-1M route while the transcript is max-sized.
    active_context_mode: str = ""

    # The active-turn transport slot every model call of ONE loop invocation
    # shares (ordinary rounds, fallback candidates and forced finalization).
    # `run_llm_loop` mints a fresh empty one at entry, so a next loop — and a
    # cold restart — begins a new turn even where the transcript is identical.
    # Opaque transport only: mechanism in `llm_claudexor.ModelTurnState`.
    model_turn_state: Optional[ModelTurnState] = None

    # Per-task browser state.
    browser_state: BrowserState = field(default_factory=BrowserState)

    # Budget tracking for usage events.
    event_queue: Optional[Any] = None
    task_id: Optional[str] = None
    # The agent binds lifecycle authority; standalone tool invocations only
    # carry attribution. Missing managed authority must never become standalone.
    task_lifecycle_bound: bool = False

    # Conversation messages for safety checks.
    messages: Optional[List[Dict[str, Any]]] = None

    # Borrowed loop trace; restored when the owning loop exits.
    _execution_trace: Optional[Dict[str, Any]] = field(default=None, repr=False)

    # Structured task constraints, e.g. skill repair payload confinement.
    task_constraint: Optional[TaskConstraint] = None
    task_contract: Dict[str, Any] = field(default_factory=dict)

    # Task depth for fork-bomb protection.
    task_depth: int = 0

    # The task began as direct chat; stays True after a pool handoff (current carrier: task_carrier).
    is_direct_chat: bool = False
    # Pre-commit review state.
    _review_advisory: List[Any] = field(default_factory=list)
    _review_iteration_count: int = 0
    _review_history: list = field(default_factory=list)

    # This work's own OpenRouter serving options per exact route (``switch_model`` route_scope="work"),
    # an immutable value replaced on each change; read through ``serving_preferences.work_route_state``.
    work_route_options: Optional[WorkRouteOptions] = None

    def __post_init__(self):
        # Process-local custody is outside the constructor and its serialized task fields.
        self._task_reviews = _TaskReviews()
        self._progress_keepers = {}  # the turn's own; shallow copies share it and a review never takes it

    _review_settled_attempts = _review_table("settled")
    _review_pending_invocations = _review_table("invocations")
    _pending_review_context = _review_table("pending")

    @property
    def call_ref(self) -> str:
        """A scoped return reference for a reviewed extension call; empty on other tools."""
        from ouroboros.extension_late_result import call_ref

        return call_ref(self)

    @property
    def owner_dm_condition(self) -> Dict[str, Any] | None:
        """Opaque constraint for this exact opted-in connector call, else None."""
        from ouroboros.place_guard import owner_dm_condition

        return owner_dm_condition(self)

    @property
    def authoring_attempt(self) -> int | None:
        """The physical attempt of this task that runs these tools, by its host-stamped owner, else ``None``: the
        author a producer stamps on words it composes now (``owner_delivery.stamp_lineage``), never a carrier's."""
        from ouroboros.terminal_time import execution_owner_attempt

        owner = self.task_metadata.get("_execution_owner") if isinstance(self.task_metadata, dict) else None
        return execution_owner_attempt(self.task_id, owner)

    def active_repo_dir(self) -> pathlib.Path:
        if self.is_workspace_mode():
            return pathlib.Path(self.workspace_root)
        from ouroboros.tool_access import project_room_lens_dir

        room = project_room_lens_dir(self)
        if room is not None:
            return room
        from ouroboros.tool_access import folderless_scratch_dir

        return folderless_scratch_dir(self) or pathlib.Path(self.repo_dir)

    def is_workspace_mode(self) -> bool:
        return (
            self.workspace_root is not None
            and bool(str(self.workspace_mode or "").strip())
            and not _registry().workspace_mode_block_reason(self)
        )

    def repo_path(self, rel: str) -> pathlib.Path:
        from ouroboros.tool_access import _resolve_target_in_selected_base

        return _resolve_target_in_selected_base(
            self, root="active_workspace", base_path=self.active_repo_dir(),
            path=str(rel), operation="read",
        )

    def drive_path(self, rel: str) -> pathlib.Path:
        from ouroboros.tool_access import _resolve_target_in_selected_base

        return _resolve_target_in_selected_base(
            self, root="runtime_data", base_path=self.drive_root,
            path=str(rel), operation="read",
        )

    def drive_logs(self) -> pathlib.Path:
        return (self.drive_root / "logs").resolve()

    def task_drive_root(self) -> pathlib.Path:
        return (pathlib.Path(self.drive_root).resolve(strict=False) / "task_drives" / _registry().task_id_for_artifacts(self)).resolve(strict=False)

    def workspace_executor_ref(self) -> Dict[str, Any]:
        if isinstance(self.executor_ref, dict) and self.executor_ref:
            return dict(self.executor_ref)
        if isinstance(self.task_metadata, dict) and isinstance(self.task_metadata.get("executor_ref"), dict):
            return dict(self.task_metadata["executor_ref"])
        return {}


@dataclass(frozen=True)
class _LentProgress:
    """A review's weak step to the callback it started with, for as long as that callback lives."""

    original: Callable[[], Any]

    def __call__(self, *args, **kwargs):
        if (callback := self.original()) is not None:
            return callback(*args, **kwargs)


def _lend_progress(source, emit):
    """Hold a method through its owner and any other callback directly. A callable that takes no weak
    reference (``__slots__``) gets a stand-in kept by the turn that lent it, so it reports while that turn lives."""
    try:
        return _LentProgress((weakref.WeakMethod if inspect.ismethod(emit) else weakref.ref)(emit))
    except TypeError:
        previous = getattr(source, "_lent_progress", None)
        if previous is not None and getattr(previous.original(), "func", None) is emit:
            return previous  # ``change_task`` puts the original back; the turn's stand-in outlives that task
        if (keepers := getattr(source, "_progress_keepers", None)) is None:
            keepers = source._progress_keepers = {}
        # The stand-in keeps the callback alive, so its id cannot name another one.
        return _LentProgress(weakref.ref(keepers.setdefault(id(emit), functools.partial(emit))))


def review_task(source):
    """Give a review the task contract and its event destinations, never the tool stack.

    Take the declared fields alone. In particular a registry, acceptance callbacks, the
    context fit and owner-mail bindings attached by a running loop never travel. The
    task's queue and fallback list receive events even when the review outlives its call.
    """
    from types import SimpleNamespace
    from ouroboros.subagent_messages import TaskProgress

    borrowed = {"messages", "_execution_trace", "model_turn_state", "browser_state", "last_owner_delivery",
                "unconfirmed_routing_acts", "pending_restart_request", "emit_progress_fn",
                "_review_advisory", "_review_history", "_review_iteration_count"}
    values = {f.name: getattr(source, f.name) for f in fields(ToolContext)
              if f.name not in borrowed and hasattr(source, f.name)}
    if isinstance(source, ToolContext):
        task = ToolContext(**values)
        task._task_reviews = source._task_reviews
    else:
        task = SimpleNamespace(**values)
    metadata = getattr(source, "task_metadata", None)
    task.task_metadata = dict(metadata) if isinstance(metadata, dict) else {}
    # Bound after construction at task start or Resume. CostCeiling is immutable.
    for name in ("task_attempt", "task_started_at", "root_task_id", "server_usage_bus", "execution_id",
                 "deadline_ts", "_cost_ceiling"):
        if hasattr(source, name):
            setattr(task, name, getattr(source, name))
    if isinstance(policy := getattr(source, "_cost_stop_policy", None), dict):
        task._cost_stop_policy = dict(policy)
    emit = getattr(source, "emit_progress_fn", None)
    if isinstance(emit, (TaskProgress, _LentProgress)) or not callable(emit):
        task.emit_progress_fn = emit  # a nested review keeps the one weak step to the original callback
    else:  # Standalone callers can lend an arbitrary callback, even an agent method.
        task.emit_progress_fn = task._lent_progress = _lend_progress(source, emit)
    return task
