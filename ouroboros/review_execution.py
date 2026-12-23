"""Review execution: how a reviewer slot is delivered.

This module is everything BELOW the review seam — delivery routes and the typed result handed
back, and each route's own prompt rendering. ``review_substrate`` keeps the
policy above the seam (attempt rails, persistence, parsing, actor projection,
quorum) and knows only that a route exists.

The dependency runs one way: this module never imports the coordinator.

A session verdict is trusted as structured output only when the run reports
``outputConformance == "passed"``; otherwise it falls to the strict parse, then
light-model extraction, and any landing below the requested ``outputSchema`` is
disclosed as ``capability_delta``.
"""

from __future__ import annotations

from contextlib import ExitStack

from types import SimpleNamespace
from ouroboros.delegate_engine_claims import ordinary_sender, start_claim_policy
from ouroboros.delegate_invocation import QUEUED_WITHOUT_RUN_ID
from ouroboros.owner_pause import OwnerPauseRefused, run_operation

from ouroboros.config import runtime_setting
from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait, monotonic_now, operation_wait_scope

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Optional, Tuple

from ouroboros.review_slot_cancel import (  # noqa: F401 — re-exported seam surface
    ReviewSessionSucceededResultUnavailable,
    _cancel_honesty_clause,
    _interaction_outlives_slot,
    _natural_success_terminal,
    _slot_cancel_outcome,
)
from ouroboros.review_dispatch import bind_api_review_paid_stamp, invoke_late_review_paid_stamp, invoke_review_paid_stamp, review_operation_binding
from ouroboros.usage_accounting import POSITIVE_PHYSICAL_ATTEMPT_STATES, BillingAuthorityUnavailable
from ouroboros.delegate_custody_usage import (
    ReviewAttemptCosts, observe_failed_review_send, observe_session_usage, run_names, session_model_delta,
)
from ouroboros.delegate_start_instructions import READONLY_SOURCE_SCOPE
from ouroboros.helper_receipt import service_gap_fact
from ouroboros.review_frames import frames_for_send, send_with_frames
from ouroboros.triad_review import (
    TWO_PART_SESSION_OUTPUT_SCHEMA,
    default_output_contract,
    request_output_shape,
    review_output_shape,
)
from ouroboros.deadline_utils import (
    bounded_seconds, caller_deadline_arguments, owner_deadline_exhausted,
    review_transport_timeout,
)
from ouroboros.config import get_finalization_grace_sec
from ouroboros.review_session_custody import (
    REVIEW_START_LOOKUP_ONLY, bind_review_session_run, checkpoint_pending_invocation, failed_start_seat_evidence,
    fresh_unsent_close_error, collect_session_output, join_recorded_review_continuation, pin_credit_review_launch,
    continuation_send_source, recorded_review_shape, recover_review_start, refuse_budget_pausing_send,
    rejoin_recorded_review, review_prepaid_start, review_recovery_facts, review_start_after_refusal, review_start_failure,
    review_start_submission, send_review_start, settle_unbound_review_start,
    retire_orphaned_review_registration as _retire_orphaned_review_registration,
)
from ouroboros.review_session_preparation import (
    effective_route_carries_schema, first_start_slot, prepare_review_session_request, prepare_review_transfer,
    render_review_session_prompt, review_poll_window, review_rejoin_prompt, review_route_capabilities,
    require_review_start_current, sent_review_output_schema, staged_start_options,
)
from ouroboros.review_seat_outcome import contract_parts
from ouroboros.review_session_usage import (pending_custody_facts, review_event_identity, session_custody_attribution,
                                             session_failure_identity, session_invocation_fields, session_usage_facts, session_usage_chain)
if TYPE_CHECKING:  # annotations only — importing the substrate here would cycle
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot

log = logging.getLogger("review_execution")
class ReviewRouteKind(str, Enum):
    """Closed set of review delivery routes.

    A route says HOW a reviewer slot is driven, never WHICH vendor tool runs it:
    ``api_chat`` is a chat-completions call, ``agent_session`` is a hosted agent
    session. There is deliberately no ``codex``/``claude``/``cursor`` member —
    per-harness knowledge belongs behind the transport, not in the substrate.
    """

    API_CHAT = "api_chat"
    AGENT_SESSION = "agent_session"


def delivery_retrieves(route: Any, native_retrieval: Any) -> bool:
    """THE delivery-class predicate: does this reviewer row read the subject
    with its own tools (a hosted session, or an api row saved with the
    ``native`` delivery — bounded native tool rounds) instead of receiving the
    assembled packet?

    One definition for every caller — slot properties, admission, packet fit
    and the surfaces' request builders — so a delivery class can never be
    recognised by one caller and missed by another. ``route`` may be a
    ``ReviewRouteKind`` or its wire string; ``native_retrieval`` is the row's
    own explicit delivery fact. Every pool row carries a catalog id, so the id
    is NOT a delivery signal (F8) and this predicate no longer reads one."""
    return (
        str(getattr(route, "value", route) or "") == ReviewRouteKind.AGENT_SESSION.value
        or bool(native_retrieval)
    )

class ReviewRouteUnavailable(RuntimeError):
    """Typed refusal for a route with no executor in this build.

    A missing route fails loudly on its own slot; it never falls back to another
    route, model, or profile. ``code`` is the machine-readable refusal vocabulary
    (a ``route_health`` reason or a site code); "" is an uncoded raise. ``held_before_send``: a control or source check refused
    a selected continuation whose START is durably never handed off (``never_handed_off``), so its token keeps the fate
    it had (``review_custody``).
    """

    def __init__(self, message: str, *, code: str = "", held_before_send: bool = False) -> None:
        super().__init__(message)
        self.code = str(code or "")
        self.held_before_send = bool(held_before_send)

class ReviewPollUnavailable(ReviewRouteUnavailable):
    """A bound review run remains the slot's paid attempt but cannot be observed here:
    the selected gateway did not prove its store, or reads through the slot deadline
    and the deadline cancel/read-back failed (#1547). Custody stays ``in_flight`` for
    a later attach-only observation; no terminal or negative receipt is implied."""

    def __init__(self, message: str, *, run_id: str) -> None:
        super().__init__(message, code="review_poll_unavailable")
        self.delegated_run_started, self.delegated_run_id = True, str(run_id or "")

def _deadline_exhausted_error(
    message: str = "owner deadline leaves no dispatch window",
) -> ReviewRouteUnavailable:
    return ReviewRouteUnavailable(message, code="deadline_exhausted")

class ReviewSessionWaitingOnUser(RuntimeError):
    """A delegated review session parked on an interactive question (F18).

    Review slots are non-interactive by contract: nothing host-side answers a
    reviewer's AskUserQuestion, so waiting out the engine's answer timeout burns
    the whole slot budget in silence. The poller terminates the slot EARLY —
    cancelled through the verified-cancel path under the typed reason
    ``review_session_waiting_on_user`` — and this failure names the pending
    question plus the cancel's HONEST outcome (BR1-1): "host-cancelled" only on
    a ``confirmed`` verified receipt whose terminal is the cancel's own — a
    confirmed natural ``failed``/``interrupted`` is attributed to the run
    itself (BR2-2); anything unverified says the run may still be live, and a
    verify read that finds the run already SUCCEEDED never raises this at all
    (completion wins). Answering support for hosted review lanes is a
    deliberate non-goal (owner: no host-wait for a review lane; see docs/ARCHITECTURE.md).
    """

def slot_delivery(slot: Any) -> str:
    """The delivery a slot runs on — `api_chat` (packet), `native_tool_rounds`
    (an api row bound to a configured subagent) or `agent_session` — the same
    names the executors stamp on actor usage."""
    if getattr(slot, "route", None) is ReviewRouteKind.AGENT_SESSION:
        return "agent_session"
    return "native_tool_rounds" if getattr(slot, "retrieves", False) else "api_chat"


# Policy keys a retrieving executor consumes itself (`review_native_episode`,
# `AgentSessionReviewExecutor`); the rendered Policy JSON omits them so the api
# pack states the review contract once, in its governance segment.
ROUTE_OWNED_POLICY_KEYS = frozenset({"output_contract", "native_data_root"})


def review_output_contract(request: ReviewRequest) -> str:
    """The surface's output contract — the required keys and the DEGRADED
    escape hatch — as ONE text every delivery honours: the api pack renders it
    into its byte-stable governance segment, and a surface hands the same text
    to its retrieving rows as ``policy["output_contract"]``. The output SHAPE is
    the separate form fact ``review_output_shape`` the canonicalizer consumes."""
    return (
        "Return JSON with keys: verdict (PASS|FAIL|DEGRADED), findings "
        "([{severity, item, evidence, recommendation}]), and summary. "
        "If you cannot judge because evidence is missing, return DEGRADED and explain."
    )


def _render_prompt_parts(request: ReviewRequest, slot: ReviewSlot) -> tuple[str, str, str]:
    """Return (stable_governance, task_stable, dynamic_evidence) for one slot.

    Cache segmentation (v6.74.0, B1): the byte-stable governance instruction and
    the task-stable contract (goal/scope/checklist/policy — stable across the
    review rounds of ONE task) are the two cache-marked segments; the
    mutable tail (subject, evidence, refs) is never marked, and the slot label
    lives at its TAIL so concurrent same-model slots share a warm prefix."""
    evidence = json.dumps(request.evidence, ensure_ascii=False, indent=2, default=str)
    refs = json.dumps(request.evidence_refs, ensure_ascii=False, indent=2, default=str)
    policy = json.dumps(
        {k: v for k, v in request.policy.items() if k not in ROUTE_OWNED_POLICY_KEYS},
        ensure_ascii=False, indent=2, default=str,
    )
    stable = (
        "You are an independent Ouroboros reviewer slot.\n"
        f"Surface: {request.surface}\n"
        f"Role hint: {slot.role_hint or 'general reviewer'}\n\n"
        "The review subject and evidence packet arrive in the user message.\n\n"
        + review_output_contract(request)
        + "\n\n"  # trailing separator: block-flattening providers glue segments
    )
    task_stable = (
        "Review goal:\n"
        f"{request.goal}\n\n"
        "Declared scope:\n"
        f"{request.scope or '(not specified)'}\n\n"
        "Checklist / acceptance criteria:\n"
        f"{request.checklist or '(none supplied)'}\n\n"
        "Policy:\n"
        f"{policy}"
        "\n\n"  # trailing separator inside the cache-marked segment (r1 #3)
    )
    dynamic = (
        "Subject:\n"
        f"{request.subject}\n\n"
        "Evidence refs:\n"
        f"{refs}\n\n"
        "Evidence packet:\n"
        f"{evidence}\n\n"
        # Slot identity stays at the TAIL of the mutable part so duplicate
        # same-model reviewer slots share one warm prefix for the whole prompt.
        f"Slot: {slot.slot_id}"
    )
    return stable, task_stable, dynamic


def _render_prompt(request: ReviewRequest, slot: ReviewSlot) -> str:
    """Flat compatibility view; segments carry their own trailing separators,
    so this equals what a block-flattening provider actually receives."""
    stable, task_stable, dynamic = _render_prompt_parts(request, slot)
    return stable + task_stable + dynamic


# Provider hard limit on declared cache breakpoints; asserted on every final payload (B1).
_MAX_PROMPT_CACHE_BREAKPOINTS = 4


def assert_cache_breakpoint_cap(messages: List[Dict[str, Any]]) -> None:
    count = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            count += sum(
                1 for block in content
                if isinstance(block, dict) and block.get("cache_control")
            )
    if count > _MAX_PROMPT_CACHE_BREAKPOINTS:
        raise AssertionError(
            f"prompt declares {count} cache breakpoints "
            f"(cap {_MAX_PROMPT_CACHE_BREAKPOINTS})"
        )


def _request_messages(request: ReviewRequest, slot: ReviewSlot) -> List[Dict[str, Any]]:
    slot_messages = (request.slot_messages or {}).get(str(slot.slot_id or ""))
    source_messages = slot_messages if slot_messages is not None else request.messages
    if source_messages:
        messages = [
            dict(message) if isinstance(message, dict) else {"role": "user", "content": str(message)}
            for message in source_messages
        ]
        assert_cache_breakpoint_cap(messages)  # the cap covers EVERY final payload
        return messages
    # Default shape is cache-friendly (v6.74.0, B1): two cache-marked system
    # segments — the byte-stable governance instruction and the task-stable
    # contract (goal/scope/checklist/policy, unchanged across a task's
    # review rounds) — followed by the unmarked mutable evidence tail as
    # the user message. The large evidence body changes every round by design
    # and is honestly not cached.
    from ouroboros.tools.review_helpers import cached_prompt_blocks

    stable, task_stable, dynamic = _render_prompt_parts(request, slot)
    system_blocks = cached_prompt_blocks(stable)
    system_blocks.extend(cached_prompt_blocks(task_stable))
    messages = [
        {"role": "system", "content": system_blocks},
        {"role": "user", "content": dynamic},
    ]
    assert_cache_breakpoint_cap(messages)
    return messages


def _messages_char_count(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else message
        if isinstance(content, list):
            total += sum(len(str(block.get("text", block))) if isinstance(block, dict) else len(str(block)) for block in content)
        else:
            total += len(str(content or ""))
    return total


@dataclass(frozen=True)
class ReviewAssignment:
    """Immutable slot job: same task and evidence, route-specific delivery."""

    request: ReviewRequest
    slot: ReviewSlot
    call_id: str = ""
    call_type: str = ""
    # Canonical/budget drive for delegated custody; the API route never reads it.
    custody_root: Any = None
    dispatch_stamp: Any = None
    review_record_id: str = ""  # only an exact rejoin; not part of the wire or operation identity

    @property
    def route(self) -> ReviewRouteKind:
        return self.slot.route


@dataclass(frozen=True)
class ReviewAttemptResult:
    """Typed outcome of ONE physical attempt, whatever the route."""

    message: Any
    usage: Dict[str, Any]
    raw_text: str


class ReviewSlotExecutor:
    """Route-specific delivery for one assignment.

    Owns ONLY transport: how the assignment is rendered for its route and how a
    single physical attempt is sent. Attempt policy, persistence, parsing, actor
    projection and quorum stay with ``ReviewCoordinator``.
    """

    route: ClassVar[ReviewRouteKind]

    def __init__(self, assignment: ReviewAssignment, *, llm: Any = None):
        self.assignment = assignment
        self.llm = llm
        self.attempt_costs = ReviewAttemptCosts()
        self.usage_observer: Optional[Callable[[Dict[str, Any]], None]] = None
        self.answer_observer: Optional[Callable[[], None]] = None

    def _observe_usage(self, usage: Optional[Dict[str, Any]]) -> None:
        self.attempt_costs.observe(usage, self.usage_observer)

    def _output_contract(self) -> str:
        contract = str((self.assignment.request.policy or {}).get("output_contract") or "")
        return contract or default_output_contract(request_output_shape(self.assignment.request))

    def prompt_payload(self) -> Dict[str, Any]:
        """Route-owned projection of what will actually be sent (for the durable
        prompt record). Rendered lazily: a route that never builds the big API
        pack must never pay for building it."""
        raise NotImplementedError

    def prompt_chars(self) -> int:
        raise NotImplementedError

    def execute(self) -> ReviewAttemptResult:
        raise NotImplementedError

    def failure_custody(self) -> Dict[str, Any]:
        return {}

    def restore_custody(self, _state: Dict[str, Any]) -> None:
        return None

    def set_pending_invocation_checkpoint(
        self, _checkpoint: Optional[Callable[[str], None]],
    ) -> None:
        return None


class ApiChatReviewExecutor(ReviewSlotExecutor):
    """The chat-completions route: the historical ``LLMClient.chat`` path."""

    route = ReviewRouteKind.API_CHAT

    def __init__(self, assignment: ReviewAssignment, *, llm: Any = None):
        super().__init__(assignment, llm=llm)
        self._messages: List[Dict[str, Any]] | None = None
        self._chat_kwargs: Dict[str, Any] | None = None

    @property
    def messages(self) -> List[Dict[str, Any]]:
        """Lazily rendered, then memoized: the prompt record and every physical
        attempt of this slot share ONE rendering, byte-identical to what the
        substrate has always produced."""
        if self._messages is None:
            self._messages = _request_messages(self.assignment.request, self.assignment.slot)
        return self._messages

    def prompt_payload(self) -> Dict[str, Any]:
        return {"messages": self.messages}

    def prompt_chars(self) -> int:
        return _messages_char_count(self.messages)

    def _kwargs(self) -> Dict[str, Any]:
        request, slot = self.assignment.request, self.assignment.slot
        if self._chat_kwargs is None:
            self._chat_kwargs = {
                "model": slot.model,
                "chat_conversation_id": self.assignment.call_id,
                "model_role": slot.model_role,
                "model_account_override": slot.session_profile,
                "reasoning_effort": slot.effort,
                "processing_preference": slot.processing_preference,
                "max_tokens": int(request.max_tokens or slot.max_tokens),
                "temperature": request.temperature if request.temperature is not None else slot.temperature,
                "no_proxy": bool(request.no_proxy),
                # Keep stable per-surface affinity; same-model slots intentionally share it.
                "cache_affinity": f"{request.surface}:{request.task_id or 'review'}",
                "use_local": bool(slot.use_local),
            }
            default_temperature = getattr(request, "default_temperature", None)
            if default_temperature is None:
                default_temperature = getattr(slot, "default_temperature", None)
            if default_temperature is not None:
                self._chat_kwargs["default_temperature"] = default_temperature
        # Recompute this per physical send because the executor is reused for retries.
        self._chat_kwargs["timeout"] = review_transport_timeout(
            slot.model,
            getattr(slot, "transport_timeout_sec", None),
            getattr(request, "deadline_at", ""),
            bool(slot.use_local),
        )
        self._chat_kwargs.update(caller_deadline_arguments(getattr(request, "deadline_at", ""),
                                getattr(self, "_logical_deadline_monotonic", None), reserve_sec=get_finalization_grace_sec()))
        # The author's frames join this physical send only; the prompt record keeps the text messages.
        self._chat_kwargs["messages"] = frames_for_send(self)
        return self._chat_kwargs

    def execute(self) -> ReviewAttemptResult:
        return send_with_frames(self, self._send)

    def _send(self) -> ReviewAttemptResult:
        chat_kwargs = self._kwargs()
        chat = getattr(self.llm, "chat", None)
        async_chat = getattr(self.llm, "chat_async", None)
        if not callable(chat) and not callable(async_chat):
            raise ReviewRouteUnavailable("api_chat client exposes no callable transport", code="api_chat_unavailable")
        deadline_at = str(getattr(self.assignment.request, "deadline_at", "") or "")
        if owner_deadline_exhausted(deadline_at=deadline_at, reserve_sec=get_finalization_grace_sec()):
            raise _deadline_exhausted_error()
        from ouroboros.remote_recipients import seated_review

        with bind_api_review_paid_stamp(self.assignment.dispatch_stamp), seated_review(self.assignment.slot):
            try:
                if callable(chat):
                    msg, usage = chat(**chat_kwargs)
                else:
                    msg, usage = asyncio.run(async_chat(**chat_kwargs))
            except BaseException as exc:
                # A provider-ambiguous exception is positive evidence that the
                # physical boundary was crossed even when a test adapter or old
                # transport did not enter usage_accounting's canonical marker.
                # The coordinator wraps raw stamps once-only, so this fallback
                # cannot double-charge a route that already marked dispatch.
                capture = getattr(exc, "physical_attempt_capture", None)
                if str(getattr(capture, "state", "") or "") in POSITIVE_PHYSICAL_ATTEMPT_STATES:
                    self._stamp_failed = invoke_late_review_paid_stamp(self.assignment.dispatch_stamp, error=exc)
                self.attempt_costs.failed(observe_failed_review_send(self.usage_observer, exc))
                raise
        # Null/non-object provider messages follow the caller's empty-response rail.
        raw_text = str(msg.get("content") or "") if isinstance(msg, dict) else ""
        self._observe_usage(usage)
        return ReviewAttemptResult(message=msg, usage=usage, raw_text=raw_text)


# ---------------------------------------------------------------------------
# Route configuration.
#
# Per-row delivery lives on the catalog's reviewer rows (the review pool,
# ``OUROBOROS_SUBAGENTS`` ``delivery`` field); the phase-5 per-row route envs
# (``OUROBOROS_REVIEW_ROUTES`` / ``OUROBOROS_SCOPE_REVIEW_ROUTES``) are
# RETIRED settings keys (ABI-10) and are ignored — a row built outside the
# structured config is pinned ``api_chat`` explicitly. The one surviving key
# below names the shared session target as an OPAQUE
# ``harness[=model][:effort]`` spec (Claudexor's own reviewer-panel spelling —
# no codex/claude/cursor member anywhere in this module).
# ---------------------------------------------------------------------------

REVIEW_SESSION_ROUTE_ENV = "OUROBOROS_REVIEW_SESSION_ROUTE"


def review_session_route() -> Any:
    """The configured session target for delegated review slots (or ``None``).

    Reuses the subagent-harness spelling and parser verbatim; when the review
    key is unset the subagent route is the target, so an owner who configured
    ONE delegated route does not have to configure it twice.
    """
    from ouroboros.subagents import get_subagent_harness, parse_subagent_harness

    raw = str(runtime_setting(REVIEW_SESSION_ROUTE_ENV, "")).strip()
    route = parse_subagent_harness(raw)
    if route is not None: return route
    if raw and raw.lower() != "off":
        # Same silent-typo class as the subagent key's reader: a non-empty value
        # that parses to nothing would quietly re-route review sessions onto the
        # subagent route as if the review key were never set.
        log.warning(
            "%s is set but unparseable (%r) — review sessions are OFF until it "
            "reads harness[=model][:effort]",
            REVIEW_SESSION_ROUTE_ENV, raw)
    return None if raw else get_subagent_harness()


# ---------------------------------------------------------------------------
# Typed verdict for a delegated session (D19 / plan 5.4).
# ---------------------------------------------------------------------------

# The ASK: sent as ``outputSchema`` only when the EFFECTIVE route can carry it
# (D19) — judged on the pinned harness's live manifest, never on the static
# adapter flag alone, because the flag describes the adapter and not the
# transport this run actually rides. The run's own reported
# ``outputConformance == "passed"`` is the only thing that lets the structured
# payload be TRUSTED as the verdict (never run success).
REVIEW_SESSION_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["findings"],
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["item", "verdict", "severity", "reason"],
                "properties": {
                    "item": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
                    "severity": {"type": "string", "enum": ["critical", "advisory"]},
                    "reason": {"type": "string"},
                    "obligation_id": {"type": "string"},
                },
            },
        },
    },
}


def review_session_output_schema(surface: str, shape: str = "") -> Optional[Dict[str, Any]]:
    """The session verdict schema, shaped to the SURFACE's own clean contract.

    The shared schema admits ``{"findings": []}`` — the honest clean verdict for an
    ordinary advisory reviewer. Skill Review's structured findings schema has
    ``minItems: 1``; its plain contract also accepts ``[]``. The commit gate's ``two_part`` shape asks for
    contract B's one object; a ``report`` surface for NO schema — its prose passes verbatim.
    ``shape`` is the request's own when it names one (``triad_review.request_output_shape``).
    """
    shape = shape or review_output_shape(surface)
    if shape in ("report", "two_part"):
        return {"two_part": TWO_PART_SESSION_OUTPUT_SCHEMA}.get(shape)
    if shape == "plan_reply":
        # The planning organ's reply object (prose, the participant's own objections and
        # withdrawals): the generic item/verdict shape would conform-and-launder it.
        from ouroboros.tools.plan_packet import PLAN_REPLY_SESSION_OUTPUT_SCHEMA

        return PLAN_REPLY_SESSION_OUTPUT_SCHEMA
    if surface != "skill_review":
        return REVIEW_SESSION_OUTPUT_SCHEMA
    shaped = json.loads(json.dumps(REVIEW_SESSION_OUTPUT_SCHEMA))
    shaped["properties"]["findings"]["minItems"] = 1
    return shaped

from ouroboros.review_verdict_extraction import (  # noqa: F401 — re-exported seam surface
    _EXTRACT_MAX_CHARS,
    _extract_verdict_via_light_model,
    _strictly_parseable,
    canonicalize_session_verdict, successful_ask_answer, verdict_disclosure,
)


# ---------------------------------------------------------------------------
# The agent-session route: configured access in a delegated checking copy, or readonly.
# ---------------------------------------------------------------------------

# Layered by Claudexor into the harness's native system-prompt channel: the role of an
# explicitly readonly seat (writable seats get the checking-copy instructions instead).
_REVIEW_SESSION_INSTRUCTIONS = (
    "You are a delegated read-only REVIEWER session. Retrieve the evidence "
    "yourself. " + READONLY_SOURCE_SCOPE + "Use the tools your read-only mode actually "
    "gives you: read files and search, and — only if command execution is "
    "among them, which read-only frequently withholds — read-only git commands "
    "(git diff --cached, git log, git show). Review the frozen snapshot the host "
    "assigned; supplemental sources cannot substitute a live tree for it. Reading "
    "the tree directly is a complete substitute; a review is not incomplete for lacking a shell. Do "
    "not modify anything and do not run history-moving git commands. Your final "
    "answer must follow the output contract in the task EXACTLY; your host "
    "parses it structurally, and prose around the verdict is a non-response."
)

_SESSION_POLL_SEC = 3.0
_CLAUDEXOR_MAX_SECONDS = 604_800
_OWN_WINDOW = object()  # an executor no custody bound: it resolves its slot's own window


@dataclass(frozen=True)
class SessionInvocation:
    """Immutable caller identity and delivery policy, so a seat cannot pair another slot's route with its ID.

    ``retry_state`` stays the caller's mutable dict so exact pending custody returns to the retry owner.
    """

    task_id: str
    surface: str
    slot_id: str
    timeout_sec: Optional[float]  # None = no logical window: the run is sent without maxSeconds
    logical_key_extra: tuple = ()
    output_schema: Optional[Dict[str, Any]] = None
    session_route: Any = None
    instructions: str = _REVIEW_SESSION_INSTRUCTIONS
    retry_state: Optional[Dict[str, Any]] = None
    reconcile_only: bool = False
    use_thread: bool = False
    thread_id: str = ""
    dispatch_stamp: Any = None
    operation_id: str = ""
    pending_invocation_checkpoint: Optional[Callable[[str], None]] = None
    owner_deadline_at: str = ""
    # The facts dict request preparation fills (input limit, a turn delivered as sources); None = a fresh one.
    source_delivery: Optional[Dict[str, Any]] = None
    # #1609: the seat's configured technical access ('' = historical read-only) and its wave's frozen checking source.
    access: str = ""
    checking_source: Optional[Dict[str, Any]] = None
    answer_binding: Optional[Dict[str, Any]] = None
    first_send_only: bool = False
    review_record_id: str = ""
    continuation_sends: Optional[Dict[str | tuple[str, str], bool]] = None  # the call's own ledger (review_price)
    host_sources: Optional[Dict[str, Any]] = None  # a staged result seat's typed host files


def _complete_review_observation(gateway: Any, run_id: str, detail: Dict[str, Any],
                                 poll_deadline: float) -> Tuple[bool, Dict[str, Any]]:
    """Classify the terminal observation on the slot clock before collecting remote facts."""
    from ouroboros.delegate_collection import complete_terminal_facts

    late = time.monotonic() >= poll_deadline
    return late, complete_terminal_facts(gateway, run_id, detail)


def _submit_review_wire(gateway, thread_id, request, token, replay, transfer, delivery_facts, *, scope=None, start=None,
                        author_check=None):
    """Keep a remote result's prepared transfer, wire measurement and first-send end on its own non-thread start."""
    from copy import deepcopy
    from functools import partial

    from ouroboros.delegate_engine_claims import before_create
    from ouroboros.delegate_registration_policy import read_review_scope_trust
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if scope is not None and request.get("access") == "full" and not getattr(gateway, "stages_workspace", False):
        drive, workspace = scope
        before_create(token, create_check=partial(read_review_scope_trust, gateway, drive, request, workspace))
    if thread_id is None and getattr(gateway, "stages_workspace", False):
        options = staged_start_options(gateway, delivery_facts, recovering=replay, prepared_transfer=transfer, start=start)
        fence = None
        if author_check is not None:
            def after_staging(posted=None):
                nonlocal fence
                try:
                    author_check()
                except ReviewRouteUnavailable as exc:  # the remote gateway must account for the staged folder
                    fence = ClaudexorUnavailable(exc.code, str(exc))
                    if posted is not None:
                        fence._remote_posted = posted
                    raise fence from exc
            options["before_post"] = options["author_check"] = after_staging
        before_posting = deepcopy(delivery_facts) if "posting" in options else None
        try:
            return gateway.start_run(request, idempotency_key=token, **options)
        except ClaudexorUnavailable as exc:
            if exc is fence or (exc.code == "remote_start_stopped" and hasattr(exc, "_remote_posted")):
                from ouroboros.remote_deadline import start_proven_unrun

                claim = getattr(exc, "engine_claim", "")
                proven = not claim and start_proven_unrun(exc, recovering=replay)
                refusal = ReviewRouteUnavailable(str(exc), code=exc.code if claim or proven else REVIEW_START_LOOKUP_ONLY)
                refusal.engine_claim, refusal.unsent = claim, proven
                raise refusal from exc
            if before_posting is not None and getattr(exc, "claim_create_skipped", False):
                # A prepared body was measured, but this call did not create the accepted run.
                delivery_facts.clear()
                delivery_facts.update(before_posting)
            raise
    return send_review_start(gateway, thread_id, request, token, replay)


def _fresh_stop(exc, recovering):
    return (not recovering and isinstance(exc, ReviewRouteUnavailable)
            and exc.code in {"stopped", "stop_unreadable", "panic", "owner_restart"})


def _read_continuation_denial(invocation, data_root, gateway, record, run_id):
    """Recheck a pending full START only after accepted custody and store checks, before a new send.

    A verified Plan snapshot suffices to report its unsent hold; admission still checks the exact row again.
    A refused replay of an entered handoff can only observe its prior outcome.
    """
    record = record or {}
    body = record.get("request") or {}
    if run_id or body.get("access") != "full" or record.get("state") != "pending":
        return
    from ouroboros.delegate_invocation import start_is_unsent
    from ouroboros.delegate_registration_policy import read_review_scope_trust
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_session_custody import continuation_send, never_handed_off

    try:
        read_review_scope_trust(gateway, data_root, body, record.get("execution_root"))
    except ClaudexorUnavailable as exc:
        unsent = (continuation_send(invocation) and start_is_unsent(record)
                  if invocation.surface == "plan_review" else never_handed_off(data_root, invocation))
        effect = "this start is still unsent" if unsent else "the earlier handoff can only be looked up"
        raise ReviewRouteUnavailable(f"{exc}; nothing was POSTed now, {effect}", held_before_send=unsent,
                                     code=exc.code if unsent else REVIEW_START_LOOKUP_ONLY) from exc


def run_delegated_review_session(*, prompt: str, root: str, custody_drive: Any,
                                 invocation: SessionInvocation) -> Dict[str, Any]:
    """Observe terminal state, full output and settlement separately; rejoin only the supplied custody token."""
    from ouroboros import delegate_custody as custody
    from ouroboros.execution_domain import seat_gateway
    from ouroboros.delegate_pending import store_facts
    from ouroboros.gateways.claudexor import ClaudexorUnavailable, final_attempt_facts
    from ouroboros.remote_deadline import start_proven_unrun
    from ouroboros.subagents import delegated_run_shape
    from ouroboros.usage_accounting import current_usage_scope
    from ouroboros.review_checking import bind_checking_thread, session_checking, terminal_seat_evidence
    task_id, surface, slot_id, timeout_sec, logical_key_extra, output_schema, \
        session_route, instructions, retry_state = session_invocation_fields(invocation)
    use_thread, thread_id = bool(invocation.use_thread), str(invocation.thread_id or "")
    root_task_id, parent_task_id, usage_custody = session_custody_attribution(current_usage_scope())
    # A reviewer never holds candidate write authority: writable access is an investigation.
    shape = delegated_run_shape(False, str(invocation.access or "readonly"))
    checking: Dict[str, Any] = {}
    state = retry_state if retry_state is not None else {}
    run_id, turn_id, run_request, invocation_id, started_custody = "", "", None, "", None
    handle, seconds = {}, 0
    retry_token = str(state.get("pending_invocation_id") or "")
    observe_bound_run = state.get("observe_bound_run_id")
    unrequested = not (retry_token or invocation.reconcile_only)
    gateway, route = None, session_route
    recovering, project_id, existing_project, generation_end = False, "", "", None  # bound on early recovery failures
    observed, summary = {}, {}  # a failure after start still names what it observed
    attempt_execution = entry = None
    delivery_facts = invocation.source_delivery if invocation.source_delivery is not None else {}
    continuations, session_usages = [], []
    start_attempted = remote_unrun = claimed = fresh_credit = False  # handoff and proven non-admission are separate facts
    author = continuation_send_source(invocation)
    launch_source = author or SimpleNamespace(drive_root=custody_drive, task_id=task_id, root_task_id=root_task_id)
    registration_resolution = None
    registry_preparation, staging = ExitStack(), ExitStack()
    try:
        record, run_id, started_custody = recover_review_start(custody, custody_drive, retry_token, task_id, surface,
            slot_id=slot_id, operation_id=str(invocation.operation_id or ""))
        if observe_bound_run and (run_id != observe_bound_run or started_custody.invocation_id != retry_token):
            raise ReviewPollUnavailable("The bound review run could not be reverified; nothing was re-sent.",
                                        run_id=observe_bound_run)
        recovering = record is not None
        if recovering:
            run_request, invocation_id = record.get("request"), retry_token
            source_request = record.get("work_order_source_request") or {}
            route, project_id, existing_project, key, schema_asked = review_recovery_facts(
                record, run_request, started_custody, root=root, prompt=review_rejoin_prompt(prompt, run_request, source_request),
                claimant_task_id=task_id, claimant_surface=surface, claimant_slot_id=slot_id,
                claimant_operation_id=str(invocation.operation_id or ""))
            delivery_facts.update(source_request)  # only a token proven this claimant's lends its recorded facts
            state.update(service_gap_fact(source_request))
            shape = recorded_review_shape(run_request)  # replay original rights and checking copy
            if shape.investigation:
                checking["custody"] = {k: str(record.get(k) or "") for k in ("authority_source", "execution_root", "target_root")}
            thread_id = str(run_request.get("_thread_id") or thread_id)
            use_thread = bool(thread_id or run_request.get("_use_thread"))
            seat_engine, gateway = seat_gateway(record, root, custody_root=custody_drive)  # the recorded engine first reads what it accepted (#3138)
            run_id, started_custody, generation_end = rejoin_recorded_review(invocation, custody_drive, gateway, record, run_id, started_custody)
            delivery_facts.update(getattr(started_custody, "work_order_source_request", None) or {})
        else:
            if (route := session_route if session_route is not None else review_session_route()) is None:
                raise ReviewRouteUnavailable(
                    f"delegated review session has no configured session route ({REVIEW_SESSION_ROUTE_ENV} / "
                    "OUROBOROS_SUBAGENT_HARNESS are empty or `off`)", code="session_route_unconfigured")
            if invocation.reconcile_only:
                raise ReviewRouteUnavailable("the exact delegated review invocation is no longer available for "
                                             "reconciliation; refusing to start a second paid run", code="review_custody_lost")
            seat_engine, gateway = seat_gateway(None, root, getattr(route, "engine", ""), custody_drive)
            pin_credit_review_launch(gateway, route, launch_source)
        if recovering and not run_id and (unproven := custody.replay_store_unproven(record, getattr(gateway, "store_identity", ""))):
            raise ReviewRouteUnavailable(f"{unproven}; the review start was not re-sent", code="invocation_store_unproven")
        _read_continuation_denial(invocation, custody_drive, gateway, record, run_id)
        if use_thread and shape.investigation and not run_id:
            from ouroboros.review_thread_continuity import require_delegated_review_threads
            require_delegated_review_threads(gateway)
        admitted_context = None if run_id else review_route_capabilities(
            gateway, route, shape, run_request, check_headroom=not (recovering or use_thread and thread_id))
        if not recovering:
            from ouroboros.delegate_registration_policy import minted_root, resolve_for_start
            if shape.investigation:  # a thread advances its own clone; a run gets a copy per operation
                checking = session_checking(gateway, facts=checking, custody_drive=custody_drive, task_id=task_id, root=root,
                    operation_id=str(invocation.operation_id or ""), source=invocation.checking_source, shape=shape, route_id=route.route_id,
                    thread_seat=f"{surface}:{slot_id}" if use_thread else "", thread_id=thread_id, delivery_facts=delivery_facts)
            invocation_id = custody.new_invocation_id()
            schema_asked = bool(output_schema) and effective_route_carries_schema(gateway, route.route_id)
            key = custody.idempotency_key(
                "review_slot", surface, slot_id, task_id, *logical_key_extra,
                route.route_id, shape.access, shape.mode, root, prompt,
            )
            project_id, owned_project_id, persistent, ephemeral, registration_resolution = resolve_for_start(
                custody_drive, gateway, root, "", shape.access, minted=minted_root(root, custody_drive), thread=use_thread,
                task_id=task_id, invocation_id=invocation_id, preparation=registry_preparation,
                used_workspace=checking.get("custody", {}).get("execution_root", ""))
            # Thread creation can bind the project even if its response is lost.
            existing_project = project_id if use_thread or not owned_project_id else ""
            if use_thread:
                from ouroboros.review_thread_continuity import ensure_review_thread
                thread_id = ensure_review_thread(
                    gateway, custody, thread_id or checking.get("thread_id", ""), route=route, root=root,
                    workspace_root=checking.get("thread_root", ""), ephemeral=ephemeral,
                    surface=surface, slot_id=slot_id, task_id=task_id, access=shape.access)
                if shape.investigation:
                    bind_checking_thread(custody_drive, task_id, f"{surface}:{slot_id}", thread_id)
            run_request = prepare_review_session_request(
                invocation, route, prompt=prompt, root=root, ephemeral=ephemeral,
                thread_id=thread_id, schema_asked=schema_asked,
                shape=shape, execution=checking.get("execution"), instructions=checking.get("instructions", ""),
                input_limit=(getattr(gateway, "ask_input_limits", lambda: {})() or {}).get(route.route_id),
                source_root=custody_drive, delivery_facts=delivery_facts, gateway=gateway, admitted_context=admitted_context)
        if not run_id:
            refuse_budget_pausing_send(invocation, launch_source.task_id, generation_end, custody_drive)
            transfer = None if recovering else staging.enter_context(
                prepare_review_transfer(gateway, run_request, invocation_id, delivery_facts))
            if (not recovering and invocation.owner_deadline_at and owner_deadline_exhausted(
                deadline_at=invocation.owner_deadline_at, reserve_sec=get_finalization_grace_sec())):
                raise _deadline_exhausted_error()
            # The cap the stored body itself sends (a replay keeps its bytes); absence = clock off, 0.
            seconds = (bounded_seconds(run_request["maxSeconds"], default=1, maximum=_CLAUDEXOR_MAX_SECONDS)
                       if "maxSeconds" in run_request else 0)
            slot = {} if recovering else first_start_slot(gateway)  # a remote slot's exact end rides its START row
            claim_mode, claimed = start_claim_policy(gateway, first=not recovering, record=record)
            with ordinary_sender(custody_drive, invocation_id, task_id, claim_mode) as (sender, claim_fields), staging:
                try:  # the paid stamp follows the start row, before any POST: a refusal proven unsent spends no wave
                    requested = custody.record_start_requested(  # an adopted registration is held while it lands
                        custody_drive, gateway=gateway, registration_resolution=registration_resolution,
                        run_id="", task_id=task_id, idempotency_key=key, invocation_id=invocation_id,
                        operation_id=str(invocation.operation_id or ""), max_seconds=seconds, request=run_request, **slot,
                        project_id=project_id, project_owned=bool(project_id) and not existing_project,
                        **({"project_persistent": use_thread or persistent} if registration_resolution is not None else {}),
                        route=route.route_id, surface=surface, slot_id=slot_id,
                        **store_facts({"handshake_store_id": getattr(gateway, "store_identity", ""), "store_identity_unproven": True}),
                        root_task_id=root_task_id, parent_task_id=parent_task_id,  # #112: recovery replays the row's lineage
                        work_order_source_request=delivery_facts, prompt_cache_ttl=delivery_facts.get("prompt_cache_ttl"),
                        **review_prepaid_start(invocation, run_request, first=unrequested and not recovering),
                        **usage_custody, **checking.get("custody", {}), **seat_engine, **claim_fields)
                except BillingAuthorityUnavailable as exc:  # raised before any row or POST: unsent, unpaid, unrequested
                    raise ReviewRouteUnavailable(f"{exc}; the delegated review session was NOT started",
                                                 code="billing_authority_unavailable") from exc
                except BaseException as exc:  # an ambiguous write can be replayed; a registry refusal preceded the write
                    if isinstance(exc, OwnerPauseRefused) or getattr(exc, "registration_claim_refused", False):
                        raise
                    unrequested = False
                    invoke_review_paid_stamp(invocation.dispatch_stamp)
                    raise
                # Keep the process-held use through the read, including for manual seats without a task.
                fresh_credit = bool(requested and unrequested and "creditApproval" in run_request)
                unrequested = False  # an inconsistent write may still have left a pending record
                if not fresh_credit:
                    invoke_review_paid_stamp(invocation.dispatch_stamp)
                if not requested:  # no POST was sent, but a False write may still have landed
                    raise ReviewRouteUnavailable("the durable start-request row could not be written; the delegated "
                                                 "review session was NOT started", code="start_request_row_unwritable")
                state.update(pending_invocation_id=invocation_id, **service_gap_fact(delivery_facts))
                if surface == "plan_review" and (delivery_facts.get("turn_sources") or {}).get("prompt"):
                    state["paged_invocation"] = invocation_id
                checkpoint_pending_invocation(
                    checkpoint=invocation.pending_invocation_checkpoint, invocation_id=invocation_id,
                    state=state, on_failure=lambda: None)  # The outer boundary owns cleanup.

                replay_source = launch_source if recovering and author is None else None

                def submit(first_handoff=False):
                    nonlocal start_attempted
                    start_attempted = True  # Admission and preparation are not a POST.
                    return _submit_review_wire(gateway, thread_id if use_thread else None, run_request, invocation_id, recovering and not first_handoff,
                        transfer, delivery_facts,
                        author_check=lambda: require_review_start_current(
                            launch_source, continuing=author is not None, replay_source=replay_source),
                        scope=(custody_drive, checking.get("custody", {}).get("execution_root")), start=record or slot)

                try:
                    handle = run_operation(launch_source, review_start_submission(invocation, generation_end, custody_drive,
                        launch_source, submit, request=run_request, start=record, token=invocation_id, claimed=claimed,
                        first=not recovering, fresh_credit=fresh_credit, replay_source=replay_source,
                        submit_first=lambda: submit(True), sender=sender, gateway=gateway))
                except ClaudexorUnavailable as exc:
                    remote_unrun = start_proven_unrun(exc, recovering=recovering, staged=getattr(gateway, "stages_workspace", False))
                    if remote_unrun:
                        raise
                    started_custody, handle = review_start_after_refusal(
                        custody_drive, gateway, invocation_id, exc, claimed=claimed, delivery_facts=delivery_facts, request=run_request)
            transfer = None  # The prepared closure must not retain staging state into polling.
            if not (run_id := str(handle.get("runId") or handle.get("jobId") or "")):
                raise ReviewRouteUnavailable(f"Claudexor returned a queued handle without a run id: {handle!r}",
                    code=REVIEW_START_LOOKUP_ONLY if "creditApproval" in run_request else QUEUED_WITHOUT_RUN_ID)
            turn_id = str(handle.get("turnId") or "")
        state["pending_invocation_id"] = invocation_id or retry_token
        entry, custody_durable = bind_review_session_run(custody, custody_drive, started_custody, handle,
            route=route, shape=shape, coordinates={"root": root, "surface": surface, "slot_id": slot_id}, seconds=seconds,
            run_id=run_id, task_id=task_id, idempotency_key=key, invocation_id=invocation_id or retry_token,
            project_id=project_id, project_owned=bool(project_id) and not existing_project, project_persistent=bool(use_thread and project_id),
            prompt_cache_ttl=(ttl if isinstance((ttl := delivery_facts.get("prompt_cache_ttl")), dict) else None),
            continuation_of=str((record or {}).get("continuation_of") or "") if recovering else "",
            root_task_id=root_task_id, parent_task_id=parent_task_id, **usage_custody, **checking.get("custody", {}),
            work_order_source_request=delivery_facts if delivery_facts.get("first_send_basis") else {}, **seat_engine)
        run_id = state["delegated_run_id"] = entry.run_id
        window = review_poll_window(timeout_sec, generation_end, fresh_credit=fresh_credit)
        poll_deadline = time.monotonic() + window
        detail = _poll_session_terminal(gateway, custody, custody_drive, entry, run_id, window)
        seen_runs = {run_id}
        while True:
            late_success, detail = _complete_review_observation(gateway, run_id, detail, poll_deadline)
            summary, observed = custody.summary_of(detail), final_attempt_facts(detail, run_id)
            attempt_execution = detail.get("attemptExecution")
            if (run_state := str(summary.get("state") or "")) == "succeeded" or observe_bound_run:
                break
            successor = join_recorded_review_continuation(gateway, custody_drive, entry, detail, invocation,
                seen=seen_runs, checking=checking)  # a copy gap rides checking: the successor is still observed
            if successor is None:
                break
            continuations.append({"from_run_id": run_id, "run_id": successor.run_id,
                                  "resumable": summary.get("resumable") or detail.get("resumable") or {}})
            session_usages.append(session_usage_chain(run_id, requested_route=str(entry.route_id), observed_attempt=observed,
                summary=summary, attempt_execution=attempt_execution, previous=[], ledger_recorded=entry.ledger_recorded))
            entry, run_id = successor, successor.run_id
            observed, summary = {}, {}  # Prior-run facts never belong to an unobserved successor.
            attempt_execution = None
            turn_id = ""  # A successor is never the stopped run's thread turn.
            seen_runs.add(run_id)
            state["delegated_run_id"] = run_id
            detail = _poll_session_terminal(gateway, custody, custody_drive, entry, run_id,
                                            max(0.0, poll_deadline - time.monotonic()))
        if shape.investigation:  # every terminal turn retains its outputs and delta; a continuable stop keeps its copy
            checking["evidence"] = checking.get("legacy_capture_gap") or terminal_seat_evidence(custody_drive, task_id,  # a gap: never an old receipt
                str(invocation.operation_id or ""), detail, hold=run_state != "succeeded" and bool(summary.get("resumable") or detail.get("resumable")))
        settlement = custody.settle_run(custody_drive, gateway, entry, detail)
        text, earlier, refusal = collect_session_output(custody_drive, gateway, entry, detail, settlement, registry_preparation,
            binding=invocation.answer_binding if custody_durable else None, timeout_sec=poll_deadline - time.monotonic())
        thread_receipt: Dict[str, Any] = {}
        if refusal is None and use_thread:
            thread_receipt, thread_id, turn_id = _session_thread_receipt(gateway, thread_id, run_id, turn_id, route, observed,
                continued=bool(continuations), run_names=custody.held_run_names(detail, run_id))
        for key in ("pending_invocation_id", "delegated_run_id", "service_gap"):  # the gap leaves with its token
            state.pop(key, None)
        if refusal is not None:
            raise refusal
        usage = session_usage_chain(run_id, requested_route=str(entry.route_id), observed_attempt=observed,
            summary=summary, attempt_execution=attempt_execution, previous=session_usages, ledger_recorded=entry.ledger_recorded)
        return {
            "run_id": run_id, "thread_id": thread_id, "turn_id": turn_id, "thread_receipt": thread_receipt,
            "profile_continuity_receipt": thread_receipt.get("profile_continuity") or {}, "earlier_assistant_output": earlier,
            "text": text, "ask_answer_framed": bool(text and successful_ask_answer(detail, run_id)),
            "answer_read_invocation_id": entry.invocation_id if custody_durable else "",
            "conformance": str(summary.get("outputConformance") or "").strip().lower(), "schema_asked": schema_asked,
            "sent_output_schema": sent_review_output_schema(run_request),
            "custody_durable": custody_durable, "idempotent_recovery": recovering,
            "late_success_accepted": late_success, "settlement": settlement,
            "review_source_delivery": delivery_facts, "review_continuations": continuations,
            "route_id": str(entry.route_id), "run_dir": str(summary.get("runDir") or ""),
            "effective_route_ids": [observed["harness_id"]] if observed.get("harness_id") else [],
            "observed_attempt": observed, "model": observed.get("model", ""),
            "usage": usage, "spend": usage["cost_disclosed_usd"], "spend_estimated": usage["cost_estimated"],
            # Applied account/access are verbatim telemetry; request echo is not proof.
            "applied_profile": observed.get("profile_id", ""),
            "auth_route_receipt": summary.get("authRoute") or {},
            "applied_access": str(summary.get("effectiveAccess") or ""),
            "requested_access": shape.access, "checking_evidence": checking.get("evidence") or {},
        }
    except BaseException as failure:
        registry_preparation.close()
        exc, fate = review_start_failure(failure, custody_drive, invocation, generation_end, recovering=recovering,
                                         claimed=claimed, attempted=start_attempted, run_id=run_id, unrequested=unrequested)
        if fate in {"refused", "unsent"} or (gateway is not None and not run_id and (project_id or invocation_id)):
            owned = project_id if not existing_project and getattr(exc, "code", "") != "registration_replaced" else ""
            staged_stop = isinstance(exc, ReviewRouteUnavailable) and getattr(exc, "unsent", False) is True
            remote_unrun = remote_unrun or staged_stop
            prove_unsent = staged_stop or (not start_attempted and (fresh_credit or _fresh_stop(exc, recovering)))
            closed = settle_unbound_review_start(  # a sent refusal says so; its token and copy follow its own fate
                custody, custody_drive, state, invocation_id, definite=remote_unrun or not (recovering or start_attempted),
                remote_unrun=remote_unrun, verify_closure=prove_unsent, claim_fate=fate,
                retire=lambda **k: _retire_orphaned_review_registration(custody, gateway, custody_drive, owned, **k),
                reason=str(getattr(exc, "code", type(exc).__name__)), resolution=registration_resolution, surface=surface,
                slot_id=slot_id, task_id=task_id, root_task_id=root_task_id, parent_task_id=parent_task_id,
                **({"start_sent": True} if remote_unrun and getattr(exc, "unsent", None) is not True else {}))
            remote_unrun = closed and (remote_unrun or fate in {"refused", "unsent"})
            if prove_unsent and not fate:
                exc = fresh_unsent_close_error(exc, closed=closed)
        if gateway is not None and shape.investigation and not checking.get("evidence"):
            checking["evidence"] = failed_start_seat_evidence(custody_drive, task_id, str(invocation.operation_id or ""),
                exc, checking, invocation_id, unrequested=unrequested, posted=start_attempted, remote_unrun=remote_unrun)
        if run_id and gateway is not None:
            exc.delegated_run_started, exc.delegated_run_id = True, run_id
            carried = getattr(exc, "checking_terminal_detail", None)
            if isinstance(carried, dict) and run_id in run_names(carried) and custody.is_terminal(carried):
                summary, observed = custody.summary_of(carried), final_attempt_facts(carried, run_id)
                attempt_execution = carried.get("attemptExecution")
            exc.delegated_usage = session_usage_chain(run_id, requested_route=str(getattr(route, "route_id", "") or ""),
                observed_attempt=observed, summary=summary, attempt_execution=attempt_execution, previous=session_usages,
                source_delivery=delivery_facts, ledger_recorded=bool(getattr(entry, "ledger_recorded", False)))
            if continuations:
                exc.delegated_usage["review_continuations"] = continuations
        if checking.get("evidence"):
            exc.checking_evidence = checking["evidence"]
        if exc is not failure:
            raise exc from failure
        raise
    finally:
        with staging:
            if gateway is not None:
                gateway.close()


def _session_thread_receipt(gateway: Any, thread_id: str, run_id: str, turn_id: str, route: Any,
                            observed: Dict[str, Any], *, continued: bool,
                            run_names: Any = ()) -> Tuple[Dict[str, Any], str, str]:
    """The thread receipt of the seat's final run, with the thread and turn it names."""
    from ouroboros.review_thread_continuity import review_thread_receipt as receipt_for

    try:
        receipt = receipt_for(gateway, thread_id, run_id, turn_id,
                              expected_profile=str(getattr(route, "profile_id", "") or ""),
                              applied_profile=observed.get("profile_id", ""), run_names=run_names)
    except ReviewRouteUnavailable as exc:
        if not continued or exc.code != "review_thread_receipt_missing":
            raise
        # continueFrom may move the session or use an evidence packet.
        # Collect its answer without claiming it advanced the old thread.
        receipt, thread_id = {"prior_thread_id": thread_id, "run_id": run_id,
                              "status": "continuation_not_in_thread"}, ""
    return receipt, thread_id, str(receipt.get("turn_id") or turn_id)


def _observe_session(gateway: Any, run_id: str, remaining: float, streak: Any) -> tuple:
    """One strict read of a live run on what remains of the slot clock: ``(detail, None)``,
    or ``({}, failure)`` when the run could not be observed (transport, timeout, 5xx,
    unreadable body) — it is still live, so polling continues (#1547). A received 4xx
    about the run propagates while the window is open; a spent window takes the 1 ms
    read whose silence means only "still unobserved"."""
    from ouroboros.delegate_progress import bounded_poll
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    try:
        return bounded_poll(gateway, run_id, max(0.0, remaining), strict=True), None
    except ClaudexorUnavailable as exc:
        if remaining > 0 and 400 <= exc.status_code < 500:
            raise
        log.log(logging.DEBUG if streak is not None else logging.WARNING,
                "delegated review session %s could not be observed (%s); polling continues", run_id, exc)
        return {}, exc


def _await_session_attention(gateway: Any, run_id: str, seen: Optional[str], remaining: float) -> tuple:
    """Hold on the engine's compact wait until the run needs attention or the slot's remaining
    window ends: ``(due, token, held, detail)``. ``due`` says the detail read is now owed (a
    question, a terminal, a problem row, or an engine without the wait, where every beat reads
    the detail as before); ``token`` is echoed as ``seen`` only after that read (the engine's
    token, or the acknowledgement of a problem row, so the engine holds again instead of
    answering the same problem at once); ``held`` says the engine waited, so the loop sleeps
    nothing; ``detail`` is a detail the adapter already read in this call (an engine that lost
    the route), handed on so the slot never reads it twice. A hole, on the catalog or on the
    wait, leaves the run unobserved for this beat and the detail read decides."""
    from ouroboros.gateways import claudexor_observation as observation
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC, ClaudexorUnavailable
    bound = min(remaining, SHORT_POLL_TIMEOUT_SEC)
    try:
        if not observation.wait_many_supported(gateway, timeout_sec=bound):
            return True, None, False, None
        wake = observation.wait_attention(gateway, [(run_id, seen)], wait_sec=remaining, timeout_sec=bound)
    except ClaudexorUnavailable as exc:
        if 400 <= exc.status_code < 500:
            raise
        if not observation.is_observation_hole(exc):
            log.warning("delegated review session %s attention wait refused (%s); the detail read decides", run_id, exc)
        return True, None, False, None
    if wake.hole is not None:
        return True, None, False, None  # unobserved this beat: the old path decides
    row = wake.rows[0]
    if row.detail is not None:
        return True, None, False, row.detail  # the engine lost the route: this call read the detail, once
    if row.problem is not None:  # the engine could not place the run: the addressed read says what it is
        return True, observation.ACKNOWLEDGED_PROBLEM, wake.waited, None
    return wake.needs_attention(0), row.token, wake.waited, None


def _poll_session_terminal(gateway: Any, custody: Any, custody_drive: Any, entry: Any,
                           run_id: str, seconds: float) -> Dict[str, Any]:
    """Poll a delegated review run on the slot clock; verified cancel and
    completion-wins semantics remain owned by the existing cancel seam. With no clock, a
    run no panel owns ends on its owner's control (a panel's run outlives its author, #1006)."""
    from ouroboros.delegate_registration_policy import review_owned_source
    from ouroboros.gateways.claudexor import pending_interactions as _cx_pending
    from ouroboros.gateways.claudexor_observation import question_attention
    deadline = time.monotonic() + max(0.0, float(seconds))
    owner = None if deadline < float("inf") or review_owned_source(getattr(entry, "source", "")) else current_model_wait()
    detail, unobserved = _observe_session(gateway, run_id, max(0.0, deadline - time.monotonic()), None)
    seen: Optional[str] = None
    while not custody.is_terminal(detail):
        pending = _cx_pending(detail)
        # Only a question that holds the reviewer ends its slot (claudexor #628), judged on the whole set: an async
        # one is attention and may stay unanswered; the deadline and text are the holding row's own.
        first = next((row for row in pending if row.get("delivery") != "async"), {})
        held = (pending or custody.summary_of(detail).get("waitingOnUser")) and not question_attention(detail, pending)[1]
        if held and _interaction_outlives_slot(first.get("timeout_at"), deadline):
            question = next((q for q in (str(x.get("question") or "").strip()
                                         for x in first.get("questions") or []) if q), "")
            outcome, state, carried = _slot_cancel_outcome(
                gateway, custody, custody_drive, entry, run_id, "review_session_waiting_on_user")
            settled = _natural_success_terminal(gateway, custody, run_id, state, carried)
            if settled is not None:
                return settled
            named = str(first.get("interaction_id") or "")
            error = ReviewSessionWaitingOnUser(
                f"delegated review session {run_id} paused on an interactive question"
                + (f" ({named}: {question[:300]!r})" if named or question else "")
                + " — review slots are non-interactive, so the slot terminated early and typed ("
                + _cancel_honesty_clause(outcome, state)
                + ") instead of silently burning its whole budget waiting")
            error.checking_terminal_detail = carried
            raise error
        stop = owner.control_reason() if owner is not None else None
        if stop or time.monotonic() >= deadline:
            outcome, state, carried = _slot_cancel_outcome(
                gateway, custody, custody_drive, entry, run_id, f"owner_{stop}" if stop else "review_slot_timeout")
            settled = _natural_success_terminal(gateway, custody, run_id, state, carried)
            if settled is not None:
                return settled
            if stop: raise ModelWaitInterrupted(stop)  # the cancel's verified or unverified receipt rides custody
            # Blind on both reads (the cancel/verify raised, or its verify read reached no
            # state either): nothing terminal is known, so the run is not "timed out".
            if unobserved is not None and (outcome == "cancel_attempt_exception" or (
                    outcome == custody.CANCEL_CONTAINMENT_FAULT and not state)):
                raise ReviewPollUnavailable(
                    f"delegated review session {run_id} could not be observed within the slot "
                    f"budget of {seconds:g}s and the deadline cancel/verify was unreachable too; "
                    "the run remains the slot's paid attempt and stays in flight", run_id=run_id) from unobserved
            error = TimeoutError(f"delegated review session {run_id} exceeded the slot budget "
                                 f"of {seconds:g}s (" + _cancel_honesty_clause(outcome, state) + ")")
            error.checking_terminal_detail = carried
            raise error
        remaining = max(0.0, deadline - time.monotonic())
        if remaining <= 0:
            continue
        due, token, held, fetched = _await_session_attention(gateway, run_id, seen, remaining)
        if not held or unobserved is not None:
            # The slot's own beat, unless the engine held the call AND the last addressed read
            # was answered: an unanswered read leaves the same notice to wake the next call at once.
            time.sleep(min(_SESSION_POLL_SEC, remaining))
        if not due:
            continue  # the engine held the call and nothing needs the detail yet
        if fetched is not None:
            detail, unobserved = fetched, None  # one terminal detail, never a second read of the same
        else:
            detail, unobserved = _observe_session(gateway, run_id, max(0.0, deadline - time.monotonic()), unobserved)
        if unobserved is None and token is not None:
            seen = token  # acknowledged only once the rows it stands for were fetched
    return detail
def session_identity_deltas(slot: Any, facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Disclose final-attempt identity versus the frozen request, also during pure collection."""
    deltas = []
    effective_routes = facts.get("effective_route_ids") or []
    pinned = {"kind": "capability_delta", "requested": f"route {facts['route_id']} (pinned pool)"}
    if not effective_routes:
        deltas.append({**pinned, "reason": "session_route_observation_unavailable",
                       "effective": "final-attempt route observation unavailable; pinned pool could not be verified"})
    elif facts["route_id"] and set(effective_routes) != {facts["route_id"]}:
        # Belt over the pin: the request names exactly one eligible
        # harness, so the engine's receipt disagreeing is drift that must
        # surface loudly, never a quietly accepted substitute route.
        deltas.append({**pinned, "effective": "route(s) " + ", ".join(effective_routes),
                       "reason": "session_ran_off_pinned_route"})
    slot_model = str(slot.model or "")
    session_target = str(getattr(slot, "session_target", "") or "")
    if session_target:
        # Structured rows keep the opaque ``harness[=model]`` target in
        # ``slot.model`` for row identity/display, while the daemon sees
        # only the parsed model component. Compare like with like: the old
        # full-spec-vs-model comparison invented a capability delta for
        # every healthy pinned session row.
        from ouroboros.subagents import parse_subagent_harness

        parsed_target = parse_subagent_harness(session_target)
        slot_model = str(getattr(parsed_target, "model", "") or "")
    if (delta := session_model_delta(slot_model, {**(facts.get("observed_attempt") or {}), "model": facts["model"]},
                                     harness=facts.get("route_id"))):  # the seat's requested route reads its model
        deltas.append(delta)
    return deltas


def session_route_for_review_slot(slot: Any) -> Any:
    """Resolve the same opaque route for preparation and physical dispatch."""
    spec = str(getattr(slot, "session_target", "") or "")
    if spec:
        import dataclasses
        from ouroboros.subagents import parse_subagent_harness

        route = parse_subagent_harness(spec)
        if route is None:
            raise ReviewRouteUnavailable(
                f"agent_session slot {slot.slot_id} has an unparsable session target {spec!r}",
                code="session_target_unparsable")
        # The slot owns effort; a target string cannot silently override it.
        route = dataclasses.replace(route, effort=str(slot.effort or ""), engine=str(getattr(slot, "engine", "") or ""))
        pin = str(getattr(slot, "session_profile", "") or "")
        return dataclasses.replace(route, profile_id=pin) if pin else route
    route = review_session_route()
    if route is None:
        raise ReviewRouteUnavailable(
            "agent_session review slot has no configured session route "
            f"({REVIEW_SESSION_ROUTE_ENV} / OUROBOROS_SUBAGENT_HARNESS are empty or `off`)",
            code="session_route_unconfigured")
    return route


class AgentSessionReviewExecutor(ReviewSlotExecutor):
    """One pinned Claudexor run per reviewer slot.

    The coordinator owns policy; this executor never restarts for format repair.
    """
    route = ReviewRouteKind.AGENT_SESSION

    def __init__(self, assignment: ReviewAssignment, *, llm: Any = None):
        super().__init__(assignment, llm=llm)
        self._session_prompt: Optional[str] = None
        self._raw_transcript: Optional[str] = None
        self._earlier_assistant_output: dict = {}
        self._paired_verdict: Optional[ReviewAttemptResult] = None
        self._sent_output_schema: Optional[dict] = None
        self._answer_read_invocation_id = ""
        self._conformance_passed = False
        self._ask_answer_framed = False
        self._run_id = ""
        self._session_usage: Dict[str, Any] = {}
        self._deltas: List[Dict[str, Any]] = []
        # Unknown starts retain the exact invocation token for the permitted retry.
        self._retry_state: Dict[str, Any] = {}
        self._pending_invocation_checkpoint: Optional[Callable[[str], None]] = None
        # A settled run failure is replayed rather than billed twice.
        self._settled_failure: Optional[BaseException] = None
        self._first_send_only, self._continuation_sends = False, None
        self._handoff_entered = False

    # -- prompt (route-owned; never the api pack) ------------------------------

    def prompt_payload(self) -> Dict[str, Any]:
        return {"session_prompt": self.session_prompt}

    def prompt_chars(self) -> int:
        return len(self.session_prompt)

    @property
    def session_prompt(self) -> str:
        """The slot's work order, else the shared session task: same criteria and
        output contract as the API pack, but evidence is retrieved with tools.
        The surface may inline evidence; this executor never assembles the API pack.
        """
        if self._session_prompt is None:
            request, slot = self.assignment.request, self.assignment.slot
            task = str((getattr(request, "slot_session_tasks", None) or {}).get(slot.slot_id)
                       or request.session_task or "").strip()
            if not task:
                raise ReviewRouteUnavailable(
                    "agent_session slot has no session task: the surface must supply "
                    "the route-owned task text (request.session_task) — the assembled "
                    "api pack is deliberately not sendable to a session", code="session_task_missing")
            self._session_prompt = render_review_session_prompt(request, slot, task)
        return self._session_prompt
    # -- delivery --------------------------------------------------------------

    def execute(self) -> ReviewAttemptResult:
        if self._raw_transcript is not None:
            # Plan 5.5: the permitted resend repairs FORMAT locally over the
            # collected transcript; it never launches a second session.
            return self._verdict_result(force_extraction=True)
        if self._settled_failure is not None:
            # Pre-start transients retain a pending invocation and do not land here.
            raise self._settled_failure
        try:
            self._run_session()
        except BaseException as exc:
            if getattr(exc, "delegated_start_attempted", False):
                self._handoff_entered = True
            self._run_id = str(getattr(exc, "delegated_run_id", "") or self._run_id)
            started = bool(self._run_id or getattr(exc, "delegated_run_started", False))
            if started:
                self._session_usage = dict(getattr(exc, "delegated_usage", None) or session_usage_facts(self._run_id))
                observe_session_usage(self.usage_observer, self._session_usage)
            self._session_usage["checking_evidence"] = getattr(exc, "checking_evidence", None) or {}  # this attempt's own
            if not self._retry_state.get("pending_invocation_id") or getattr(exc, "code", "") == "review_continuation_handoff_unknown":
                self._settled_failure = exc
            raise
        observe_session_usage(self.usage_observer, self._session_usage)
        # Already-paid evidence: extraction runs on the operation's own wait, past an
        # expired SLOT deadline (#1547); calendar, Stop/Panic and ceiling still interrupt.
        with operation_wait_scope(current_model_wait()):
            return self._verdict_result()

    def failure_custody(self) -> Dict[str, Any]:
        failure = self._settled_failure
        run_id = self._run_id or str(getattr(failure, "delegated_run_id", "") or "")
        pending = str(self._retry_state.get("pending_invocation_id") or "")
        evidence = self._session_usage.get("checking_evidence")  # the last attempt's own, settled or pending
        return {**(session_failure_identity(self._session_usage) if run_id else pending_custody_facts(self._retry_state)),
                "delegated_run_started": bool(run_id), "delegated_run_id": run_id,
                "pending_invocation_id": pending, **({"checking_evidence": evidence} if isinstance(evidence, dict) and evidence else {}),
                **({"review_continuations": self._session_usage["review_continuations"]}
                   if self._session_usage.get("review_continuations") else {}),
                **({"delegated_start_unrequested": True} if getattr(failure, "delegated_start_unrequested", None) is True else {})}

    def restore_custody(self, state: Dict[str, Any]) -> None:
        # The logical waiter and the physical worker share this small mutable
        # custody cell so a timeout actor can durably carry a just-started run.
        self._retry_state = state

    def set_pending_invocation_checkpoint(
        self, checkpoint: Optional[Callable[[str], None]],
    ) -> None:
        # Captured by the physical worker before the logical caller may return.
        # Commit review uses it to patch the exact reserved slot before POST.
        self._pending_invocation_checkpoint = checkpoint

    def _custody_drive(self) -> Any:
        drive = self.assignment.custody_root
        if drive is None:
            raise ReviewRouteUnavailable(
                "agent_session slot has no custody root: a delegated review run "
                "must be durably custodied before it may start", code="custody_root_missing")
        return drive

    def _run_session(self) -> None:
        from ouroboros.review_continuation import PREFIX

        request, slot = self.assignment.request, self.assignment.slot
        try:  # Local argument preparation, before any delegated transport can run.
            root, drive, prompt = str(request.session_root or "").strip(), self._custody_drive(), self.session_prompt
            if not root:
                raise ReviewRouteUnavailable("agent_session slot has no repository root", code="session_root_missing")
            from ouroboros.config import get_finalization_grace_sec
            from ouroboros.deadline_utils import review_operation_timeout_sec
            # Custody's clock when it bound one (None = no window, never a fresh one); else the slot's own.
            logical_deadline = getattr(self, "_logical_deadline_monotonic", _OWN_WINDOW)
            logical_timeout = (
                review_operation_timeout_sec(getattr(slot, "timeout_sec", None), retrieves=True,
                    deadline_at=getattr(request, "deadline_at", "") or "",
                    transport_timeout_sec=getattr(slot, "transport_timeout_sec", None), reserve_sec=get_finalization_grace_sec())
                if logical_deadline is _OWN_WINDOW else None if logical_deadline is None
                else max(0.001, float(logical_deadline) - monotonic_now()))
            invocation = SessionInvocation(
                task_id=str(request.task_id or ""),
                surface=request.surface,
                slot_id=slot.slot_id,
                timeout_sec=logical_timeout,
                logical_key_extra=(self.assignment.call_id,),
                output_schema=review_session_output_schema(request.surface, request_output_shape(request)),
                session_route=session_route_for_review_slot(slot),
                retry_state=self._retry_state,
                reconcile_only=bool(getattr(request, "reconcile_only", False)),
                use_thread=request.surface == "plan_review",
                thread_id=str((request.session_threads or {}).get(slot.slot_id) or ""),
                dispatch_stamp=self.assignment.dispatch_stamp,
                operation_id=self.assignment.call_id,
                pending_invocation_checkpoint=self._pending_invocation_checkpoint,
                owner_deadline_at=str(getattr(request, "deadline_at", "") or ""),
                access=str(getattr(slot, "session_access", "") or ""),
                checking_source=getattr(request, "checking_source", None) or None,
                host_sources=getattr(request, "session_host_sources", None) or None,
                answer_binding=(review_operation_binding(request, slot, self.assignment.call_id)
                                if request.surface == "multi_model_review" else None),
                first_send_only=(request.surface == "plan_review" and self.assignment.call_id.startswith(PREFIX)
                                 or (self._first_send_only and not self._handoff_entered)),
                review_record_id=self.assignment.review_record_id,
                continuation_sends=self._continuation_sends,
            )
        except BaseException as exc:
            if not self._retry_state and not request.reconcile_only:
                exc.delegated_start_unrequested = True
            raise
        facts = run_delegated_review_session(prompt=prompt, root=root, custody_drive=drive, invocation=invocation)
        self._run_id = facts["run_id"]
        conformance = facts["conformance"]
        self._sent_output_schema = facts.get("sent_output_schema")
        self._conformance_passed = conformance == "passed" and self._sent_output_schema != {}
        self._ask_answer_framed = facts.get("ask_answer_framed") is True
        # No schema was requested for prose reports; its absence is not a downgrade.
        schema_requested = review_session_output_schema(request.surface, request_output_shape(request)) is not None
        if schema_requested and not facts["schema_asked"]:
            # An effective transport that cannot carry the schema is a landing
            # below the ask, disclosed rather than silently downgraded (D4).
            self._deltas.append({
                "kind": "capability_delta",
                "requested": "outputSchema (structured verdict)",
                "effective": f"no structured output on effective route {facts['route_id']}",
                "reason": "schema_unavailable_on_effective_route",
            })
        elif schema_requested and not self._conformance_passed:
            self._deltas.append({
                "kind": "capability_delta",
                "requested": "outputSchema (structured verdict)",
                "effective": f"outputConformance={conformance or 'absent'}",
                "reason": "schema_not_conformed_on_effective_route",
            })
        self._deltas.extend(session_identity_deltas(slot, facts))
        spend, estimated = facts["spend"], facts["spend_estimated"]
        self._session_usage = {
            # provider, resolved model, run, requested/delegated route, final observed attempt,
            # the ``claudexor`` receipt and the run summary's disclosed counters (#1578).
            **(facts.get("usage") or session_usage_facts(facts["run_id"], requested_route=facts["route_id"],
                                                         observed_attempt=facts.get("observed_attempt"))),
            **({"effort_resolution": facts["observed_attempt"]["effort_resolution"]}
               if isinstance((facts.get("observed_attempt") or {}).get("effort_resolution"), dict) else {}),
            "review_thread_id": str(facts.get("thread_id") or ""),
            "review_turn_id": str(facts.get("turn_id") or ""),
            "review_thread_receipt": facts.get("thread_receipt") or {},
            "auth_route_receipt": facts.get("auth_route_receipt") or {},
            "profile_continuity_receipt": facts.get("profile_continuity_receipt") or {},
            # APPLIED account/access (D29): what the engine's receipt disclosed, '' when
            # telemetry predates it — absent, never the requested value dressed as applied.
            "applied_profile": facts.get("applied_profile", ""),
            "applied_access": facts.get("applied_access", ""),
            # The rights this seat asked for and what its private checking copy produced.
            "requested_access": facts.get("requested_access", ""),
            **({"checking_evidence": facts["checking_evidence"]} if facts.get("checking_evidence") else {}),
            # Whether the durable start row landed: a verdict delivered by a run with NO
            # durable custody stays legible instead of looking identical to a custodied one.
            "custody_durable": bool(facts.get("custody_durable")),
            # A natural `succeeded` the slot-deadline read discovered, accepted (#1547).
            "late_success_accepted": bool(facts.get("late_success_accepted")),
            "output_conformance": conformance,
            "settlement": facts["settlement"],
            "review_source_delivery": facts.get("review_source_delivery") or {},
            "review_continuations": facts.get("review_continuations") or [],
            # The ledger row is written by settle_run (record_subscription_session);
            # cost rides here for the actor record only, finality following the
            # spendEstimated fact, never re-derived.
            "cost": (facts.get("usage") or {}).get("cost", spend if not estimated else None),
            "cost_disclosed_usd": spend,
            "cost_estimated": estimated,
            "cost_final": (facts.get("usage") or {}).get("cost_final", spend is not None and not estimated),
        }
        # What the vendor harness READ, folded from the tool-call journal the
        # engine keeps under the run directory (`run_dir`, the only witness of a
        # session's reads there is): the same usage facts a native episode folds
        # from its host-executed receipts, under the weaker `harness_observed`
        # provenance. The verdict is paid evidence, so the fold never raises out
        # of settlement — an unreadable journal is a disclosed `unobserved`.
        from ouroboros.review_session_reads import session_read_facts

        policy = request.policy or {}
        self._session_usage.update(session_read_facts(
            str(facts.get("run_dir") or ""), policy,
            session_root=str(request.session_root or ""),
            store={"root": policy.get("native_data_root") or self.assignment.custody_root,
                   "task_id": request.task_id or "review", "run_id": self._run_id,
                   "source_id": f"{self.assignment.call_id}-session-reads"}))
        # PAID EVIDENCE: the transcript always feeds the parser whole. A profile
        # continuity `cannot_verify` is telemetry, never a reason to blank it.
        self._raw_transcript = facts["text"]
        self._earlier_assistant_output = facts.get("earlier_assistant_output") or {}
        self._answer_read_invocation_id = str(facts.get("answer_read_invocation_id") or "")

    def _verdict_result(self, force_extraction: bool = False) -> ReviewAttemptResult:
        if self._paired_verdict is not None:
            return self._paired_verdict  # no second Light send for the same two source texts
        text = self._raw_transcript or ""
        if text.strip() and self.answer_observer:
            self.answer_observer()
        request, slot = self.assignment.request, self.assignment.slot
        from ouroboros.review_price import observe_light_dispatch

        with observe_light_dispatch(self._continuation_sends):
            canonical, method, extraction_usage = canonicalize_session_verdict(
                text,
                conformance_passed=self._conformance_passed and not force_extraction,
                contract=self._output_contract(),
                llm=self.llm,
                deadline_at=getattr(request, "deadline_at", "") or "",
                transport_timeout_sec=getattr(slot, "transport_timeout_sec", None),
                shape=request_output_shape(request),
                earlier_assistant_output=self._earlier_assistant_output,
                parts=tuple(contract_parts(request, slot)),
                severity_policy=(request.policy or {}).get("severity_policy"),
                ask_answer_framed=self._ask_answer_framed,
                output_schema=self._sent_output_schema,
            )
        provenance, landed = verdict_disclosure(text, self._earlier_assistant_output, canonical, method,
                                                extraction_usage, ask_answer_framed=self._ask_answer_framed)
        usage = {**self._session_usage, **({"extraction": extraction_usage} if extraction_usage else {})}
        deltas = list(self._deltas) + landed
        usage["verdict_method"] = method
        if self._earlier_assistant_output.get("retry") == "transient" and self._answer_read_invocation_id:
            if not canonical and method == "paired_verdict_unavailable":
                usage.update(pending_invocation_id=self._answer_read_invocation_id, earlier_answer_read_pending=True)
            else:  # The final stands alone. No reader will return for the optional look.
                from ouroboros.delegate_registration_policy import record_review_read

                record_review_read(self._custody_drive(), request.task_id, self._run_id, self._answer_read_invocation_id)
        # P1: the cognitive artifact is the SESSION's own output, and canonicalization
        # legitimately destroys it — a schema-conformant `{"findings": []}` becomes `[]`
        # and light extraction replaces the narrative wholesale. Keeping the transcript
        # only in this object made the decision unreconstructible the moment the process
        # ended. The raw text rides the MESSAGE, which the coordinator persists whole via
        # persist_call (redacted projection, no truncation), and the provenance below
        # says exactly which text produced which verdict.
        usage["verdict_provenance"] = {
            **provenance,
            "output_conformance": self._session_usage.get("output_conformance") or "",
            "conformance_trusted": bool(self._conformance_passed and not force_extraction),
            "raw_transcript_carrier": "message.session_transcript (durable response_ref)",
        }
        if deltas:
            usage["capability_delta"] = deltas
            self._emit_capability_delta(deltas, method)
        message = {
            "content": canonical,
            # The unmodified session output, persisted alongside the canonical form.
            "session_transcript": text,
            **({"earlier_assistant_output": self._earlier_assistant_output} if self._earlier_assistant_output else {}),
            "delegated_run_id": self._run_id,
            "verdict_method": method,
        }
        if usage.get("native_incomplete"):
            # The partial-product fact travels WITH the product, exactly as the
            # native episode carries it: a consumer reading the text alone must
            # still see that a required source went unread.
            message["native_incomplete"] = usage["native_incomplete"]
        result = ReviewAttemptResult(message=message, usage=usage, raw_text=canonical)
        if self._earlier_assistant_output and not usage.get("earlier_answer_read_pending"):
            self._paired_verdict = result
        return result
    def _emit_capability_delta(self, deltas: List[Dict[str, Any]], method: str) -> None:
        """Durable half of the disclosure (D4): every landing below what was
        asked reaches the event log, not only the actor record."""
        try:
            from ouroboros import delegate_custody as custody

            custody.emit(self._custody_drive(), "review_slot_capability_delta", {
                "run_id": self._run_id, **review_event_identity(self.assignment.request),
                "surface": self.assignment.request.surface, "slot_id": self.assignment.slot.slot_id,
                "verdict_method": method,
                "deltas": deltas,
            })
        except Exception:
            log.warning("capability_delta disclosure write failed", exc_info=True)

# Closed route table. Adding a route means adding an executor here; it never
# means adding a branch to the coordinator.
_REVIEW_ROUTE_EXECUTORS: Dict[ReviewRouteKind, type[ReviewSlotExecutor]] = {
    ReviewRouteKind.API_CHAT: ApiChatReviewExecutor,
    ReviewRouteKind.AGENT_SESSION: AgentSessionReviewExecutor,
}

def _review_route_executor(assignment: ReviewAssignment, *, llm: Any = None) -> ReviewSlotExecutor:
    """Bind a route to its executor. The ONLY place a review transport is chosen.

    Bound once per slot because the durable prompt record must be written from
    the route's own (lazily rendered) projection BEFORE the first send.
    """
    try:
        route = ReviewRouteKind(assignment.route)
    except ValueError:
        raise ReviewRouteUnavailable(f"unknown review route: {assignment.slot.route!r}", code="unknown_review_route") from None
    if route is ReviewRouteKind.API_CHAT and bool(
        getattr(assignment.slot, "native_retrieval", False)
    ):
        # A configured-subagent api row is the RETRIEVES class: same wire kind,
        # different delivery — bounded native tool rounds, never the packet.
        # Imported lazily: the native module subclasses this module's seam.
        from ouroboros.review_native_episode import NativeToolRoundReviewExecutor

        return NativeToolRoundReviewExecutor(assignment, llm=llm)
    executor_cls = _REVIEW_ROUTE_EXECUTORS.get(route)
    if executor_cls is None:
        raise ReviewRouteUnavailable(f"review route not implemented in this build: {route.value}",
                                     code="review_route_not_implemented")
    return executor_cls(assignment, llm=llm)


def _execute_slot_attempt(
    assignment: ReviewAssignment,
    *,
    llm: Any = None,
    executor: ReviewSlotExecutor | None = None,
) -> ReviewAttemptResult:
    """Run ONE physical attempt for ``assignment`` — the single execution seam.

    Everything route-specific happens at or below this call; everything above it
    (attempt rails, persistence, parsing, actor projection, quorum) is route
    agnostic. Pass the ``executor`` already bound for the prompt record so a slot
    renders its prompt once instead of once per attempt.
    """
    return (executor or _review_route_executor(assignment, llm=llm)).execute()
