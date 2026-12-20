"""Typed internal tool results with a byte-compatible legacy text adapter.

Host route and safety notes trail the producer payload in ``text``. When notes are
added, ``producer_text`` keeps the payload captured before composition and
``host_annotations`` the notes, both outside the bounded ``meta``; annotated ``text``
and the typed status stay authoritative. Unannotated results leave both fields empty.
``loop_tool_execution`` stores ``producer_text`` as a separate task source exposed as
``PRODUCER_RESULT_SOURCE_JSON`` (distinct from ``FULL_RESULT_SOURCE_JSON``) and
re-appends the notes when the annotated text is truncated.
"""

from __future__ import annotations

import json
import re
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from functools import wraps
from types import MappingProxyType
from typing import Any, Literal, Mapping

from ouroboros.platform_layer import posix_signal_name

ToolStatus = Literal["ok", "error", "blocked", "timeout", "unavailable"]
_TOOL_STATUSES = frozenset({"ok", "error", "blocked", "timeout", "unavailable"})
_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# One or more spaces: the legacy loop scan keyed on ``startswith("⚠️ ")`` and then
# looked anywhere in the first line, so a two-space warning classified there and
# would silently read as OK here. No producer emits that shape today; accepting it
# keeps the single parser from acquiring a blind spot the pair did not have.
_FIRST_MARKER_RE = re.compile(r"^⚠️ +([A-Z][A-Z0-9_]*)")
_SAFETY_SEPARATOR = "\n\n---\n"
# Host notes TRAIL the payload since #447 H1; this is the boundary a text-only
# reader uses to recover the producer payload the note was appended to.
_HOST_NOTE_SEPARATOR = "\n\n⚠️ "
_MCP_RESULT_ENVELOPE_PREFIX = "External MCP tool result from "
# The registry composes this sentence PRECISELY BECAUSE no provider ran: the name
# resolved to nothing. It is host text under a dynamic-looking name, which is the
# one place the ``ext_``/``mcp_`` name-shape proxy for "body I did not compose" is
# wrong, so both the adapter and the ordered chain read it from here.
_UNKNOWN_TOOL_PREFIX = "⚠️ Unknown tool:"
_MAX_META_ITEMS = 32
_MAX_META_BYTES = 8192
_HOST_META_KEYS = frozenset(
    {
        "route_note",
        "safety_warning",
        "safety_overridden",  # the mind's identical repeat let a DANGEROUS reading's call run (``SafetyNote``)
        "tripwire",
        "owner_state_restored",
        "light_repo_changed",
        "workspace_git_refs_changed",
    }
)
# Producer metadata keeps its exact limits. Composition may add only these
# closed, boolean host annotations, within a separately bounded byte reserve.
_MAX_HOST_META_BYTES = 256
_TOOL_RESULT_ATTR = "_active_builtin_tool_result"


@dataclass
class _ToolResultSlot:
    ctx: Any
    sentinel: object
    result: object


_TOOL_RESULT_STATE: ContextVar[_ToolResultSlot | None] = ContextVar(
    "ouroboros_builtin_tool_result",
    default=None,
)


@dataclass(frozen=True)
class ToolCodeSpec:
    """Stable meaning attached to one internal tool-result code."""

    status: ToolStatus
    outcome_bucket: str
    ui_severity: Literal["info", "warning", "error"]
    recovery: str

    def __post_init__(self) -> None:
        if self.status not in _TOOL_STATUSES:
            raise ValueError(f"invalid tool status: {self.status!r}")
        if not self.outcome_bucket:
            raise ValueError("outcome_bucket must be non-empty")
        if self.ui_severity not in {"info", "warning", "error"}:
            raise ValueError(f"invalid UI severity: {self.ui_severity!r}")
        if not isinstance(self.recovery, str) or not self.recovery:
            raise TypeError("recovery must be non-empty descriptive text")


def _code_spec(
    status: ToolStatus,
    outcome_bucket: str,
    ui_severity: Literal["info", "warning", "error"],
    recovery: str,
) -> ToolCodeSpec:
    return ToolCodeSpec(status, outcome_bucket, ui_severity, recovery)


TOOL_CODE_SPECS: Mapping[str, ToolCodeSpec] = MappingProxyType(
    {
        "OK": _code_spec("ok", "ok", "info", "none"),
        "SAFETY_WARNING": _code_spec(
            "ok",
            "ok",
            "warning",
            "review the safety warning before continuing",
        ),
        "SHELL_REGEX_AUTO_CORRECTED": _code_spec(
            "ok",
            "ok_autocorrected",
            "warning",
            "inspect the corrected command when relevant",
        ),
        "SHELL_NO_MATCH": _code_spec(
            "ok",
            "ok",
            "info",
            "none",
        ),
        "OWNER_STATE_RESTORED": _code_spec(
            "ok",
            "ok",
            "warning",
            "inspect the attempted owner-state mutation",
        ),
        "REVIEW_BLOCKED": _code_spec(
            "ok",
            "review_blocked",
            "warning",
            "address or rebut the review findings",
        ),
        "GIT_ERROR": _code_spec(
            "ok",
            "git_error",
            "warning",
            "inspect the version-control refusal",
        ),
        # #1969: an apply that had to prepare its capture returns it for inspection
        # and applies nothing. The protocol worked, so the call is no error; its own
        # bucket stays outside the success set, so no integration effect is claimed.
        "INTEGRATION_INSPECTION_REQUIRED": _code_spec(
            "ok",
            "inspection_required",
            "info",
            "read the retained capture, then decide it with a later apply",
        ),
        "LEGACY_WARNING": _code_spec(
            "ok",
            "ok",
            "warning",
            "inspect the warning before continuing",
        ),
        "LEGACY_UNTYPED": _code_spec(
            "ok",
            "untyped",
            "warning",
            "migrate the dynamic producer before consuming typed status",
        ),
        # Owner decision (batch #4, 2026-08-16): the cognitive redirect is a hint,
        # not a failure. It carried an `error` flag that the outcome classifier
        # then had to skip by name; the flag is removed at the source instead.
        "COGNITIVE_TOOL_REQUIRED": _code_spec(
            "ok",
            "ok",
            "warning",
            "use the cognitive tool named in the result text",
        ),
        "ACCESS_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "use an authority permitted by the task contract",
        ),
        # ``body_candidate.CandidateRefused``: the task's own-body candidate could not be
        # prepared, resumed or isolated; prior invocation effects are not erased.
        **{code: _code_spec("blocked", "blocked", "warning", "inspect or repair the retained body candidate")
           for code in (
            "CANDIDATE_UNAVAILABLE", "CANDIDATE_PATH_OCCUPIED", "CANDIDATE_MISSING",
            "CANDIDATE_OWNER_LIVE", "CANDIDATE_OWNER_PROCESSES_LIVE", "CANDIDATE_OWNER_CHANGED",
            "CANDIDATE_NOT_APPLICABLE", "CANDIDATE_ALREADY_OWNED", "CANDIDATE_OWNER_UNKNOWN",
            "CANDIDATE_ENVIRONMENT_UNAVAILABLE",
        )},
        "CORE_PROTECTION_BLOCKED": _code_spec(
            "blocked",
            "protected_blocked",
            "warning",
            "use the reviewed protected-write path",
        ),
        "MANAGED_BY_DEPLOYMENT": _code_spec(  # the serving checkout or a required extension (deployment_policy)
            "blocked",
            "protected_blocked",
            "warning",
            "author in a body candidate or another workspace; the administrator deploys the serving program "
            "and the extensions it requires",
        ),
        # The two demanded roots are DISTINCT codes and the merged `ROOT_REQUIRED`
        # parent is retired: the recovery walk credits a retry only when the write
        # lands on the root the redirect named, so a merged code makes that branch
        # unreachable, and leaving the parent published-by-nobody invites a future
        # reader to "simplify" the split back out.
        "ROOT_REQUIRED_USER_FILES": _code_spec(
            "blocked",
            "root_required_user_files",
            "warning",
            "retry the same write with root='user_files'",
        ),
        "ROOT_REQUIRED_ACTIVE_WORKSPACE": _code_spec(
            "blocked",
            "root_required_active_workspace",
            "warning",
            "retry the same write with root='active_workspace'",
        ),
        # Distinct for the same structural reason, and the merged `RESOURCE_BLOCKED`
        # parent retires with `ROOT_REQUIRED`: only these two names demote a
        # resource block on a read-only tool to ignored telemetry.
        "RESOURCE_CONSTRAINT_BLOCKED": _code_spec(
            "blocked",
            "resource_constraint_blocked",
            "warning",
            "use a resource the task contract allows",
        ),
        "RESOURCE_POLICY_BLOCKED": _code_spec(
            "blocked",
            "resource_policy_blocked",
            "warning",
            "use a resource the resource policy allows",
        ),
        "WORKSPACE_BLOCKED": _code_spec(
            "blocked",
            "workspace_blocked",
            "warning",
            "repair or select a valid workspace binding",
        ),
        "SHELL_CWD_BLOCKED": _code_spec(
            "blocked",
            "cwd_blocked",
            "warning",
            "select a working directory within an allowed root",
        ),
        "SUDO_INTERACTIVE_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "use non-interactive elevation or report the environment limitation",
        ),
        "SUBAGENT_SECRET_READ_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "use a gated read surface without accessing owner secrets",
        ),
        "ELEVATION_BLOCKED": _code_spec(
            "blocked",
            "elevation_blocked",
            "warning",
            "request an owner-controlled setting change",
        ),
        "CONTEXT_MODE_SELF_LOWERING_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "ask the owner to select the cognitive context mode",
        ),
        # The reference's scope-floor self-lowering code is deliberately absent:
        # that owner setting and its shell guard were retired outright in the
        # 7.0 ABI window (owner Q10=A), so the code has no producer on this
        # tree — and a code nothing publishes is a name a later reader mistakes
        # for a live outcome.
        "SAFETY_MODE_SELF_LOWERING_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "ask the owner to select the safety mode",
        ),
        "OWNER_SKILL_ATTESTATION_SELF_CALL_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "ask the owner to attest the eligible skill",
        ),
        "SKILL_STATE_WRITE_BLOCKED": _code_spec(
            "blocked",
            "skill_state_blocked",
            "warning",
            "use the reviewed skill lifecycle or owner controls",
        ),
        "GIT_VIA_SHELL_BLOCKED": _code_spec(
            "blocked",
            "git_via_shell_blocked",
            "warning",
            "use the reviewed repository mutation path for the Ouroboros runtime",
        ),
        "LIGHT_MODE_BLOCKED": _code_spec(
            "blocked",
            "light_mode_blocked",
            "warning",
            "use a permitted target or owner-selected mode",
        ),
        "LIGHT_MODE_REPO_WRITE_BLOCKED": _code_spec(
            "blocked",
            "light_mode_blocked",
            "warning",
            "use advanced, pro, or cyber_pro mode for repository writes",
        ),
        "WORKSPACE_GIT_REF_CHANGED": _code_spec(
            "blocked",
            "workspace_blocked",
            "warning",
            "leave external workspace changes as files or patch artifacts",
        ),
        "HEAL_MODE_BLOCKED": _code_spec(
            "blocked",
            "heal_mode_blocked",
            "warning",
            "stay within the admitted repair surface",
        ),
        # A completed command's observation, never a refusal: the call is no error, and
        # its own bucket keeps the note readable in the journal and the trace.
        "ARTIFACT_OUTPUT_UNDECLARED": _code_spec(
            "ok",
            "artifact_output_undeclared",
            "warning",
            "register a named file if it is a result for the human; otherwise none",
        ),
        # Family parents. Each carries the legacy status of the family the loop
        # chain matched by text prefix, so the whole family keeps landing in the
        # policy-denial partition instead of degrading execution health.
        "INTEGRATION_BLOCKED": _code_spec(
            "blocked",
            "integration_blocked",
            "warning",
            "resolve the patch integration refusal before retrying",
        ),
        "WRITE_FILE_BLOCKED": _code_spec(
            "blocked",
            "write_file_blocked",
            "warning",
            "correct the write target or content and retry",
        ),
        "EDIT_TEXT_BLOCKED": _code_spec(
            "blocked",
            "edit_text_blocked",
            "warning",
            "re-read the file and retry the edit",
        ),
        "EDIT_OPS_BLOCKED": _code_spec(
            "blocked",
            "edit_ops_blocked",
            "warning",
            "re-read the file and retry the patch or batch",
        ),
        "DATA_BLOCKED": _code_spec(
            "blocked",
            "data_blocked",
            "warning",
            "use a data surface the task contract allows",
        ),
        "SKILL_PAYLOAD_BLOCKED": _code_spec(
            "blocked",
            "skill_payload_blocked",
            "warning",
            "write inside the selected skill payload",
        ),
        "USER_FILES_PATH_BLOCKED": _code_spec(
            "blocked",
            "user_files_path_blocked",
            "warning",
            "use a path inside the owner's user files",
        ),
        "RUN_SCRIPT_BLOCKED": _code_spec(
            "blocked",
            "run_script_blocked",
            "warning",
            "use a permitted interpreter and script path",
        ),
        "SAFETY_VIOLATION": _code_spec(  # old records only: the Supervisor now returns a call or holds it
            "blocked",
            "safety_violation",
            "error",
            "choose a safe alternative",
        ),
        "SAFETY_RETURNED": _code_spec(  # its exit (the mind's repeat or the owner's card) is the one its text states
            "blocked", "safety_returned", "warning",
            "check the sources named in the return (text, account, recipient), then change or drop the call, or use "
            "the exit this return states",
        ),
        "SAFETY_UNAVAILABLE": _code_spec(  # one code, two next steps: its text names which cause held the call
            "unavailable", "safety_unavailable", "warning",
            "follow the stated cause: a check that did not answer takes the identical call in a later step; a size "
            "hold or a route's size refusal takes only the change its text names, none where the host's own evidence "
            "is what does not fit",
        ),
        "LEGACY_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "follow the refusal text",
        ),
        # Refusal codes preserve authority and phase separately. Only the
        # positive pre-entry variant proves that this handler never ran.
        "OWNER_LAUNCH_AUTHORITY_UNAVAILABLE": _code_spec(
            "unavailable", "unavailable", "warning", "follow the reported phase and reconcile prior effects before retry",
        ),
        "STOP_ACTION_CONFLICT": _code_spec(
            "blocked", "blocked", "warning", "retry the original Stop action unchanged",
        ),
        "OWNER_PAUSE_NOT_STARTED": _code_spec(
            "blocked",
            "blocked",
            "info",
            "issue the call again after the owner resumes the task",
        ),
        "OWNER_OPERATION_REFUSED": _code_spec(
            "blocked", "blocked", "warning", "reconcile prior effects before repeating the call",
        ),
        "TOOL_ADMISSION_UNAVAILABLE": _code_spec(
            "unavailable", "unavailable", "warning", "inspect the reported admission cause",
        ),
        "CAPABILITY_UNAVAILABLE": _code_spec(
            "unavailable",
            "unavailable",
            "warning",
            "enable or configure the capability",
        ),
        "IMAGE_RATE_LIMITED": _code_spec(
            "unavailable",
            "unavailable",
            "warning",
            "retry after the image window resets; the text lane is unaffected",
        ),
        "IMAGE_OUTCOME_UNKNOWN": _code_spec(
            "error",
            "error",
            "error",
            "call recover_image for the original request_id; never blind-retry generation",
        ),
        # Direct image APIs (gateways/image_api.py): the request never left the
        # host (nothing billed; a new call is safe), the provider answered with a
        # terminal refusal, or the paid response arrived but part of it could not
        # be retained (recover from the retained response, never regenerate).
        "IMAGE_NOT_DISPATCHED": _code_spec(
            "unavailable",
            "unavailable",
            "warning",
            "repair connectivity and call again; nothing was sent or billed",
        ),
        "IMAGE_PROVIDER_REJECTED": _code_spec(
            "error",
            "error",
            "error",
            "correct the request or choose another route; the provider refused this one",
        ),
        "IMAGE_RESULT_INCOMPLETE": _code_spec(
            "error",
            "error",
            "error",
            "call recover_image for the original request_id; inspect retained artifacts; do not generate again",
        ),
        "VIDEO_GENERATION_PENDING": _code_spec("ok", "video_generation_pending", "info", "observe the original job with recover_video"),
        "VIDEO_OUTCOME_UNKNOWN": _code_spec("error", "error", "error", "recover generation only; never blind-retry an upload or create"),
        "VIDEO_ARTIFACT_UNAVAILABLE": _code_spec("error", "error", "error", "recover the result of the same video job"),
        "VIDEO_GENERATION_ENDED": _code_spec("error", "error", "error", "read the provider's final state"),
        "VIDEO_NOT_DISPATCHED": _code_spec("unavailable", "unavailable", "warning", "repair the original connection or pre-dispatch cause"),
        "VIDEO_RATE_LIMITED": _code_spec("unavailable", "unavailable", "warning", "observe the provider limit; do not switch payers"),
        "VIDEO_PROVIDER_REJECTED": _code_spec("error", "error", "error", "read the original provider refusal"),
        "VIDEO_RESULT_INVALID": _code_spec("error", "error", "error", "disclose that the original returned no usable answer"),
        "VIDEO_DOWNLOAD_FAILED": _code_spec("error", "error", "error", "do not start generation to repair a download"),
        "VIDEO_ROUTE_UNAVAILABLE": _code_spec("unavailable", "unavailable", "warning", "inspect documented connection eligibility"),
        "VIDEO_TASK_REQUIRED": _code_spec("unavailable", "unavailable", "warning", "use an owner-addressable task"),
        "VIDEO_RECIPIENT_UNPROVEN": _code_spec("blocked", "blocked", "warning", "keep the original account bound; no transfer"),
        "VIDEO_UPLOAD_NOT_APPROVED": _code_spec("blocked", "blocked", "warning", "do not upload without the exact owner decision"),
        "VIDEO_POLICY_UNSUPPORTED": _code_spec("blocked", "blocked", "warning", "keep the owner's constraints"),
        "VIDEO_INPUT_INVALID": _code_spec("error", "error", "error", "use a bounded local MP4 or a valid prompt"),
        "PATH_BLOCKED": _code_spec(
            "blocked",
            "blocked",
            "warning",
            "select an input file inside the task's readable resource roots and grants",
        ),
        "MCP_CATALOG_UNAVAILABLE": _code_spec(
            "unavailable", "unavailable", "warning", "refresh or repair the MCP listing; tool absence is unknown",
        ),
        "MCP_UNAVAILABLE": _code_spec(
            "unavailable",
            "unavailable",
            "warning",
            "enable or repair the MCP provider",
        ),
        "SKILL_REVIEW_CONNECTION_UNAVAILABLE": _code_spec(
            "unavailable", "unavailable", "warning", "check the reviewer connection under Settings › Accounts and keys, then run Review",
        ),
        "SKILL_REVIEW_AUTH_REQUIRED": _code_spec(
            "unavailable", "unavailable", "warning", "add a key or sign in for the reviewer, then run Review",
        ),
        "MCP_AUTH_REQUIRED": _code_spec(
            "unavailable",
            "unavailable",
            "warning",
            "the owner signs in (Extensions → MCP servers, or a link from remote_mcp_sign_in)",
        ),
        "EXTENSION_UNAVAILABLE": _code_spec(
            "unavailable",
            "unavailable",
            "warning",
            "enable or repair the extension",
        ),
        "LEGACY_UNAVAILABLE": _code_spec(
            "unavailable",
            "unavailable",
            "warning",
            "inspect availability and retry when restored",
        ),
        "TOOL_TIMEOUT": _code_spec(
            "timeout",
            "timeout",
            "error",
            "the outcome is unknown: check what the original call did before repeating it (a plain read needs no check)",
        ),
        "MCP_TIMEOUT": _code_spec(
            "timeout",
            "timeout",
            "error",
            "reconcile the remote outcome before retrying",
        ),
        "EXTENSION_TIMEOUT": _code_spec(
            "timeout",
            "timeout",
            "error",
            "inspect extension health before retrying",
        ),
        "TOOL_ARG_ERROR": _code_spec(
            "error",
            "argument_error",
            "error",
            "correct the tool arguments",
        ),
        "UNKNOWN_TOOL": _code_spec(
            "error",
            "unknown_tool",
            "error",
            "select a registered visible tool",
        ),
        # A route's physical ceiling on schemas per request: the tools stay callable.
        "TOOL_SCHEMA_LIMIT": _code_spec(
            "unavailable",
            "resource_constraint_blocked",
            "warning",
            "load fewer schemas at once, or work on a route without the ceiling",
        ),
        "TOOL_ERROR": _code_spec(
            "error",
            "error",
            "error",
            "inspect the tool error and correct the call",
        ),
        "TOOL_INTERNAL_ERROR": _code_spec(
            "error",
            "error",
            "error",
            "inspect the internal tool contract",
        ),
        "EXECUTOR_ERROR": _code_spec(
            "error",
            "executor_error",
            "error",
            "inspect executor health and custody",
        ),
        "SHELL_ERROR": _code_spec(
            "error",
            "shell_error",
            "error",
            "correct the command or environment",
        ),
        "SHELL_EXIT_ERROR": _code_spec(
            "error",
            "non_zero_exit",
            "error",
            "inspect the command result before retrying",
        ),
        "RUN_SCRIPT_ERROR": _code_spec(
            "error",
            "run_script_error",
            "error",
            "correct the script or environment",
        ),
        "ARTIFACT_OUTPUT_ERROR": _code_spec(
            "error",
            "artifact_output_error",
            "error",
            "repair artifact registration",
        ),
        "MCP_ERROR": _code_spec(
            "error",
            "mcp_error",
            "error",
            "inspect the MCP response and provider health",
        ),
        "EXTENSION_ERROR": _code_spec(
            "error",
            "extension_error",
            "error",
            "inspect the extension response and health",
        ),
        # `SAFETY_ERROR` retires with them: its only publisher was the separator
        # count this change removed, and a code nothing publishes is a name a
        # later reader mistakes for a live outcome.
        "TOOL_REPORTED_FAILURE": _code_spec(
            "error",
            "tool_reported_failure",
            "error",
            "inspect the structured tool failure",
        ),
        "VLM_ERROR": _code_spec(
            "error",
            "vlm_error",
            "error",
            "inspect the image or vision-model requirement",
        ),
        "LEGACY_TOOL_ERROR": _code_spec(
            "error",
            "error",
            "error",
            "follow the legacy failure text",
        ),
        # Unreachable from core producers (none spells a violation now; an old
        # SAFETY_VIOLATION record is claimed by an exact branch), but a skill or
        # MCP payload can emit an arbitrary ``⚠️ X_VIOLATION`` and the legacy
        # chain gave it its own status. Ported rather than folded into `error`.
        "LEGACY_VIOLATION": _code_spec(
            "error",
            "violation",
            "error",
            "follow the reported violation text",
        ),
    }
)


@dataclass(frozen=True)
class ToolResult:
    """Internal result; ``text`` includes notes, ``producer_text`` never does.

    Producer text is captured only when the host adds annotations, before any
    composition. It is not bounded metadata and is never reconstructed from text.

    Optional producer fact: ``meta.operation_outcome="completed_no_effect"``
    describes a pre-effect refusal or completed read; ``completed`` describes
    a confirmed operation (a process can exit nonzero); ``unknown`` describes an
    unconfirmed effect even when the wrapper returned normally. Neither metadata
    nor business success grants custody settlement: the host observes handler unwind/join,
    while independent process, receipt, model and delegated owners retain their
    own unfinished work. Missing metadata does not keep a joined local call live.
    """

    status: ToolStatus
    code: str
    text: str
    meta: Mapping[str, Any] = field(default_factory=dict)
    producer_text: str | None = None
    host_annotations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not _CODE_RE.fullmatch(self.code):
            raise ValueError(f"invalid tool result code: {self.code!r}")
        spec = TOOL_CODE_SPECS.get(self.code)
        if spec is None:
            raise ValueError(f"unknown tool result code: {self.code!r}")
        if self.status != spec.status:
            raise ValueError(f"status {self.status!r} does not match {self.code} ({spec.status!r})")
        if not isinstance(self.text, str):
            raise TypeError("tool result text must be a string")
        if self.producer_text is not None and not isinstance(self.producer_text, str):
            raise TypeError("tool producer text must be a string or None")
        if not isinstance(self.host_annotations, tuple) or any(
            not isinstance(note, str) for note in self.host_annotations
        ):
            raise TypeError("host annotations must be a tuple of strings")
        raw_meta = dict(self.meta or {})
        if any(not isinstance(key, str) for key in raw_meta):
            raise ValueError("tool result meta keys must be strings")
        producer_meta = {
            key: value for key, value in raw_meta.items() if key not in _HOST_META_KEYS
        }
        if len(producer_meta) > _MAX_META_ITEMS:
            raise ValueError("tool result meta must have at most 32 non-host keys")
        try:
            encoded = json.dumps(
                raw_meta,
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
            producer_encoded = json.dumps(
                producer_meta,
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (RecursionError, TypeError, ValueError) as exc:
            raise TypeError("tool result meta must contain JSON-safe values") from exc
        producer_bytes = len(producer_encoded.encode("utf-8"))
        if producer_bytes > _MAX_META_BYTES:
            raise ValueError("tool result meta exceeds 8192 encoded bytes")
        # Keep every payload valid under the old aggregate cap, then permit
        # only the fixed host reserve beyond it as producer bytes approach it.
        total_limit = max(_MAX_META_BYTES, producer_bytes + _MAX_HOST_META_BYTES)
        if len(encoded.encode("utf-8")) > total_limit:
            raise ValueError("tool result host metadata exceeds its reserved overhead")
        object.__setattr__(self, "meta", MappingProxyType(json.loads(encoded)))


def _replace_tool_result(
    result: ToolResult,
    *,
    text: str | None = None,
    code: str | None = None,
    meta_updates: Mapping[str, Any] | None = None,
) -> ToolResult:
    """Replace immutable result fields without re-adapting its trusted facts."""

    selected_code = code or result.code
    meta = dict(result.meta)
    meta.update(dict(meta_updates or {}))
    return ToolResult(
        status=TOOL_CODE_SPECS[selected_code].status,
        code=selected_code,
        text=result.text if text is None else text,
        meta=meta,
        producer_text=result.producer_text,
        host_annotations=result.host_annotations,
    )


def _publish_tool_result(ctx: Any, result: ToolResult) -> str:
    """Publish one registry-scoped builtin result while keeping the string ABI."""

    active = _TOOL_RESULT_STATE.get()
    if active is not None and active.ctx is ctx:
        active.result = result
    elif hasattr(ctx, _TOOL_RESULT_ATTR):
        setattr(ctx, _TOOL_RESULT_ATTR, result)
    return result.text


def append_published_text(ctx: Any, text: str, suffix: str) -> str:
    """Append ``suffix`` to a handler's returned text. A typed result this invocation
    published for exactly that text grows the same suffix (status, code and meta stay),
    so the registry still pairs the returned string with its typed result."""
    if not suffix:
        return text
    prior = _published_tool_result(ctx, None)
    if isinstance(prior, ToolResult) and prior.text == text:
        return _publish_tool_result(ctx, _replace_tool_result(prior, text=text + suffix))
    return text + suffix


def _install_tool_result_sidecar(
    ctx: Any,
    sentinel: object,
) -> Token:
    """Install one context-local builtin result sentinel."""
    return _TOOL_RESULT_STATE.set(_ToolResultSlot(ctx, sentinel, sentinel))


def _published_tool_result(ctx: Any, sentinel: object) -> object:
    """Read the result published by the current builtin invocation."""
    active = _TOOL_RESULT_STATE.get()
    if active is not None:
        if active.ctx is not ctx:
            return sentinel
        if sentinel is not None and active.sentinel is not sentinel:
            return sentinel
        if active.result is active.sentinel:
            return sentinel
        return active.result
    return getattr(ctx, _TOOL_RESULT_ATTR, sentinel)


def _restore_tool_result_sidecar(token: Token) -> None:
    """Restore the enclosing invocation's context-local sidecar."""
    _TOOL_RESULT_STATE.reset(token)


def publish_no_effect(ctx: Any, result: str | ToolResult, *, tool_name: str = "") -> str:
    """Publish a producer-proven refusal before this invocation's first effect.

    Call only at the validation boundary, never on a generic error/timeout path.
    Preserve typed classification/text; this outcome fact grants no custody settlement.
    """
    prior = _published_tool_result(ctx, None)
    typed = result if isinstance(result, ToolResult) else (
        prior if isinstance(prior, ToolResult) and prior.text == result
        else LegacyTextResultAdapter.from_text(tool_name, result))
    return _publish_tool_result(ctx, _replace_tool_result(
        typed, meta_updates={"operation_outcome": "completed_no_effect"}))


def completed_local_read(handler):
    """Publish completion from a synchronous first-party reader's returned body.

    Only producers with no external work/effects to settle may use this. A
    warning, refusal or partial read is still a completed read, not permission
    to retry unknown work. Escaping exceptions publish no completion fact.
    Preserve the text ABI and any existing typed result/annotations exactly.
    """
    @wraps(handler)
    def read(ctx, *args, **kwargs):
        sentinel = object()
        token = _install_tool_result_sidecar(ctx, sentinel)
        try:
            result = handler(ctx, *args, **kwargs)
            published = _published_tool_result(ctx, sentinel)
        finally:
            _restore_tool_result_sidecar(token)
        typed = result if isinstance(result, ToolResult) else (
            published if isinstance(published, ToolResult) and published.text == result
            else LegacyTextResultAdapter.from_text(handler.__name__, result))
        typed = _replace_tool_result(typed, meta_updates={"operation_outcome": "completed_no_effect"})
        return typed if isinstance(result, ToolResult) else _publish_tool_result(ctx, typed)
    return read


def launch_refusal_result(reason: str | Exception, *, not_started: bool | None = None) -> ToolResult:
    """A refused submission does not erase earlier effects of its invocation."""
    from ouroboros.owner_pause import LaunchBusy, NOT_STARTED_TEXT, _TOOL_OPERATION
    from ouroboros.store import StoreError

    if not_started is None:
        not_started = getattr(reason, "invocation_not_started", None)
        active = _TOOL_OPERATION.get()
        if not_started is None and active:
            with active[2]["phase_lock"]:
                not_started = active[2].get("not_started")
    store_refusal = isinstance(reason, StoreError)
    physical = (getattr(reason, "reason", None) or f"{type(reason).__name__}: {reason}"
                if isinstance(reason, (LaunchBusy, StoreError)) else None)
    semantic = "store_unavailable" if store_refusal else str(reason)
    unavailable = store_refusal or semantic == "owner_launch_authority_unavailable"
    code = ("TOOL_ADMISSION_UNAVAILABLE" if store_refusal else
            "OWNER_LAUNCH_AUTHORITY_UNAVAILABLE" if unavailable else
            "OWNER_PAUSE_NOT_STARTED" if not_started is True else "OWNER_OPERATION_REFUSED")
    phase = ("NOT STARTED — the tool handler was not entered." if not_started is True else
             "This submission was refused; the invocation may already have effects. "
             "Reconcile those effects before repeating the call.")
    if not_started is True and semantic in {"owner_pause_authority_unreadable", "model_sleep_authority_unreadable"}:
        phase = ("NOT STARTED — pause/sleep authority could not be read. The tool handler was not entered; "
                 "repair the authority before retrying.")
    elif not_started is True and semantic == "operation_already_returned":
        phase = "NOT STARTED — this invocation has ended; it cannot submit more work."
    detail = f"{semantic}; launch reason: {physical}" if physical is not None else semantic
    text = (NOT_STARTED_TEXT if not_started is True and semantic == "owner_pause"
            else f"⚠️ {code}: {phase}")
    return ToolResult(status="unavailable" if unavailable else "blocked", code=code,
                      text=f"{text} ({detail})",
                      meta={"owner_pause_not_started": not_started is True,
                            "control_reason": semantic,
                            **({"launch_reason": physical} if physical is not None else {})})


def _publish_process_result(
    ctx: Any,
    code: str,
    text: str,
    *,
    exit_code: int | None = None,
    signal_name: str = "",
    artifact_registered: bool = False,
    shell_regex_auto_corrected: bool = False,
    meta: Mapping[str, Any] | None = None,
) -> str:
    """Publish process facts; only the executor producer can certify completion."""

    facts = dict(meta or {})
    if exit_code is not None:
        facts["exit_code"] = int(exit_code)
        if int(exit_code) < 0 and not signal_name:
            signal_name = posix_signal_name(abs(int(exit_code)))
    if signal_name:
        facts["signal"] = signal_name
    if artifact_registered:
        facts["artifact_registered"] = True
    if shell_regex_auto_corrected:
        facts["shell_regex_auto_corrected"] = True
    return _publish_tool_result(
        ctx,
        ToolResult(
            status=TOOL_CODE_SPECS[code].status,
            code=code,
            text=text,
            meta=facts,
        ),
    )


def _wrap_run_script_process_result(
    ctx: Any,
    result: str,
    audit_note: str,
    script_path: Any,
    note_meta: Mapping[str, Any] | None = None,
) -> str:
    """Republish an inner shell result after the exact run-script text wrapper."""

    if str(result).lstrip().startswith("⚠️"):
        # The result already owns line 1 with its own typed marker, which is what
        # the failure classifier reads — the note appends after it.
        tail = f"\n{audit_note}" if audit_note else ""
        wrapped = f"{result}{tail}\n# script_path={script_path}"
    else:
        # The script's own answer leads; the undeclared-output note trails it, as
        # in run_command: a first-line `⚠️ IDENTIFIER` reads as a refusal.
        wrapped = f"# script_path={script_path}\n{result}" + (f"\n\n{audit_note}" if audit_note else "")
    base = _published_tool_result(ctx, None)
    if isinstance(base, ToolResult) and base.text == result:
        code = "ARTIFACT_OUTPUT_UNDECLARED" if audit_note and base.status == "ok" else base.code
        return _publish_tool_result(
            ctx,
            _replace_tool_result(base, text=wrapped, code=code, meta_updates=note_meta),
        )
    return wrapped


_EXACT_IDENTIFIER_CODES = MappingProxyType(
    {
        "ACCESS_DENIED": "ACCESS_BLOCKED",
        "MCP_AUTH_REQUIRED": "MCP_AUTH_REQUIRED",
        "TOOL_ACCESS_BLOCKED": "ACCESS_BLOCKED",
        "ACTING_NO_WORKSPACE_BLOCKED": "ACCESS_BLOCKED",
        "ACTING_SUBAGENT_BLOCKED": "ACCESS_BLOCKED",
        "ACTING_SUBAGENT_TOOL_NOT_GRANTED": "ACCESS_BLOCKED",
        "LOCAL_READONLY_SUBAGENT_BLOCKED": "ACCESS_BLOCKED",
        "MUTATIVE_SUBAGENTS_DISABLED": "ACCESS_BLOCKED",
        "CORE_PROTECTION_BLOCKED": "CORE_PROTECTION_BLOCKED",
        "MANAGED_BY_DEPLOYMENT": "MANAGED_BY_DEPLOYMENT",
        "ROOT_REQUIRED_USER_FILES": "ROOT_REQUIRED_USER_FILES",
        "ROOT_REQUIRED_ACTIVE_WORKSPACE": "ROOT_REQUIRED_ACTIVE_WORKSPACE",
        "USER_FILES_PATH_BLOCKED": "USER_FILES_PATH_BLOCKED",
        "OWNER_PAUSE_NOT_STARTED": "OWNER_PAUSE_NOT_STARTED",
        "OWNER_LAUNCH_AUTHORITY_UNAVAILABLE": "OWNER_LAUNCH_AUTHORITY_UNAVAILABLE",
        "OWNER_OPERATION_REFUSED": "OWNER_OPERATION_REFUSED",
        "TOOL_ADMISSION_UNAVAILABLE": "TOOL_ADMISSION_UNAVAILABLE",
        "STOP_ACTION_CONFLICT": "STOP_ACTION_CONFLICT",
        "COGNITIVE_TOOL_REQUIRED": "COGNITIVE_TOOL_REQUIRED",
        "RESOURCE_CONSTRAINT_BLOCKED": "RESOURCE_CONSTRAINT_BLOCKED",
        "RESOURCE_POLICY_BLOCKED": "RESOURCE_POLICY_BLOCKED",
        "TOOL_SCHEMA_LIMIT": "TOOL_SCHEMA_LIMIT",
        "DATA_READ_BLOCKED": "DATA_BLOCKED",
        "DATA_LIST_BLOCKED": "DATA_BLOCKED",
        "WORKSPACE_MODE_BLOCKED": "WORKSPACE_BLOCKED",
        "WORKSPACE_GIT_BLOCKED": "WORKSPACE_BLOCKED",
        "WORKSPACE_SHELL_BLOCKED": "WORKSPACE_BLOCKED",
        "WORKSPACE_EXECUTOR_STATE_WRITE_BLOCKED": "WORKSPACE_BLOCKED",
        "LIGHT_MODE_BLOCKED": "LIGHT_MODE_BLOCKED",
        "LIGHT_MODE_REPO_WRITE_BLOCKED": "LIGHT_MODE_REPO_WRITE_BLOCKED",
        "WORKSPACE_GIT_REF_CHANGED": "WORKSPACE_GIT_REF_CHANGED",
        "OWNER_STATE_RESTORED": "OWNER_STATE_RESTORED",
        "HEAL_MODE_BLOCKED": "HEAL_MODE_BLOCKED",
        "ARTIFACT_OUTPUT_UNDECLARED": "ARTIFACT_OUTPUT_UNDECLARED",
        "ARTIFACT_OUTPUT_ERROR": "ARTIFACT_OUTPUT_ERROR",
        "SAFETY_VIOLATION": "SAFETY_VIOLATION",
        "SAFETY_RETURNED": "SAFETY_RETURNED",
        "SAFETY_UNAVAILABLE": "SAFETY_UNAVAILABLE",
        "CAPABILITY_UNAVAILABLE": "CAPABILITY_UNAVAILABLE",
        "MCP_DISABLED": "MCP_UNAVAILABLE",
        "MCP_SKILL_UNAVAILABLE": "MCP_UNAVAILABLE",  # a skill-bound server whose skill cannot run it now
        # Catalog gaps differ from proven absence and disabled providers.
        "MCP_CATALOG_UNAVAILABLE": "MCP_CATALOG_UNAVAILABLE",
        "MCP_TOOL_NOT_FOUND": "UNKNOWN_TOOL",
        "MCP_TOOL_DISALLOWED": "ACCESS_BLOCKED",
        "MCP_TOOL_TIMEOUT": "MCP_TIMEOUT",
        "MCP_TOOL_ERROR": "MCP_ERROR",
        "TOOL_TIMEOUT": "TOOL_TIMEOUT",
        # #440 fix-forward markers (upstream failure prefixes, typed here): an
        # abandoned call's void result is the call's own timeout; the
        # hung-session backlog refusal is browser unavailability.
        "BROWSER_SESSION_RETIRED": "TOOL_TIMEOUT",
        "BROWSER_ACTION_OUTCOME_UNKNOWN": "TOOL_ERROR",
        "BROWSER_BACKLOG_RETIRED_SESSIONS": "LEGACY_UNAVAILABLE", "BROWSER_PREPARING": "LEGACY_UNAVAILABLE",
        # imagegen typed markers: the same no-blind-retry contract as the
        # browser unknown-outcome marker, with the rate window its own lane.
        "IMAGE_RATE_LIMITED": "IMAGE_RATE_LIMITED",
        "IMAGE_OUTCOME_UNKNOWN": "IMAGE_OUTCOME_UNKNOWN",
        "IMAGE_NOT_DISPATCHED": "IMAGE_NOT_DISPATCHED",
        "IMAGE_PROVIDER_REJECTED": "IMAGE_PROVIDER_REJECTED",
        "IMAGE_RESULT_INCOMPLETE": "IMAGE_RESULT_INCOMPLETE",
        "PATH_BLOCKED": "PATH_BLOCKED",
        "TOOL_ARG_ERROR": "TOOL_ARG_ERROR",
        "INVALID_ARG": "TOOL_ARG_ERROR",
        "CHILD_RESULT_DISPOSITION_INVALID": "TOOL_ARG_ERROR",
        # The routing refusal family, homed exactly like the steer receipts above:
        # a refused or unconfirmed promote/route scheduled nothing, so the agent
        # must SEE it, while the refusal is the host's answer and not the agent's
        # own execution failure (recorded, never degrading).
        "STEER_REJECTED": "TOOL_REPORTED_FAILURE",
        "STEER_UNCONFIRMED": "TOOL_REPORTED_FAILURE",
        "PROMOTE_REJECTED": "TOOL_REPORTED_FAILURE",
        "PROMOTE_UNCONFIRMED": "TOOL_REPORTED_FAILURE",
        "ROUTE_REJECTED": "TOOL_REPORTED_FAILURE",
        "ROUTE_UNCONFIRMED": "TOOL_REPORTED_FAILURE",
        "ROUTING_UNCONFIRMED": "TOOL_REPORTED_FAILURE",
        "NEEDS_MANUAL_TARGET": "TOOL_REPORTED_FAILURE",
        # ensure_project_scope joined the same rail (a refused/unconfirmed bind scoped
        # nothing durably); cross-focus refusals split availability from policy.
        "SCOPE_REJECTED": "TOOL_REPORTED_FAILURE", "SCOPE_UNCONFIRMED": "TOOL_REPORTED_FAILURE",
        "FOCUS_PROJECTION_UNAVAILABLE": "LEGACY_UNAVAILABLE", "FOCUS_TASK_NOT_LIVE": "LEGACY_UNAVAILABLE",
        "FOCUS_STALE": "LEGACY_BLOCKED", "TOOL_FORBIDDEN": "LEGACY_BLOCKED", "FOCUS_SOURCE_UNRESOLVED": "LEGACY_UNAVAILABLE", "FOCUS_SOURCE_UNRETAINED": "LEGACY_UNAVAILABLE",
        "TOOL_ERROR": "TOOL_ERROR",
        "TOOL_INTERNAL_ERROR": "TOOL_INTERNAL_ERROR",
        "EXECUTOR_UNAVAILABLE": "LEGACY_UNAVAILABLE",
        "SHELL_EXIT_ERROR": "SHELL_EXIT_ERROR",
        "SHELL_NO_MATCH": "SHELL_NO_MATCH",
        "SHELL_ERROR": "SHELL_ERROR",
        "SHELL_ARG_ERROR": "SHELL_ERROR",
        "SHELL_CMD_ERROR": "SHELL_ERROR",
        "SHELL_CWD_BLOCKED": "SHELL_CWD_BLOCKED",
        "SUDO_INTERACTIVE_BLOCKED": "SUDO_INTERACTIVE_BLOCKED",
        "SUBAGENT_SECRET_READ_BLOCKED": "SUBAGENT_SECRET_READ_BLOCKED",
        "ELEVATION_BLOCKED": "ELEVATION_BLOCKED",
        "CONTEXT_MODE_SELF_LOWERING_BLOCKED": "CONTEXT_MODE_SELF_LOWERING_BLOCKED",
        "SAFETY_MODE_SELF_LOWERING_BLOCKED": "SAFETY_MODE_SELF_LOWERING_BLOCKED",
        "OWNER_SKILL_ATTESTATION_SELF_CALL_BLOCKED": "OWNER_SKILL_ATTESTATION_SELF_CALL_BLOCKED",
        "SKILL_STATE_WRITE_BLOCKED": "SKILL_STATE_WRITE_BLOCKED",
        "GIT_VIA_SHELL_BLOCKED": "GIT_VIA_SHELL_BLOCKED",
        "RUN_SCRIPT_BLOCKED": "RUN_SCRIPT_BLOCKED",
        "REVIEW_BLOCKED": "REVIEW_BLOCKED",
        "GIT_ERROR": "GIT_ERROR",
        "INTEGRATE_DELEGATED_INSPECT_CAPTURE": "INTEGRATION_INSPECTION_REQUIRED",
        # #1657: source-confirmed refusals/failures with invariant meanings.
        # These reuse existing codes; no suffix rule or custody/completion fact
        # is inferred from text. In particular, conflict/partial/overflow and
        # interrupted publication can follow effects that must be retained.
        "SEND_LINKS_NO_CHAT": "LEGACY_UNAVAILABLE",
        "SEND_LINKS_TOO_MANY": "TOOL_ARG_ERROR",
        "ESCALATE_PARENT_SETTLED": "LEGACY_UNAVAILABLE",
        "ESCALATE_UNWRITTEN": "TOOL_ERROR",
        "FILE_TOO_LARGE": "TOOL_ARG_ERROR",
        "SKILL_EXEC_EXTENSION": "TOOL_ARG_ERROR",
        "SKILL_EXEC_GRANT_REQUIRED": "LEGACY_BLOCKED",
        "SKILL_EXEC_ARGV_TOO_LARGE": "TOOL_ARG_ERROR",
        "SKILL_EXEC_OVERFLOW": "TOOL_ERROR",
        "SKILL_REPAIR_STALE": "LEGACY_BLOCKED",
        "SERVICE_ALREADY_RUNNING": "LEGACY_BLOCKED",
        "CHERRY_PICK_CONFLICT": "TOOL_ERROR",
        "RESTORE_PARTIAL": "TOOL_ERROR",
        "EVOLUTION_AUTHORITY_REVOKED": "LEGACY_BLOCKED",
        "EVOLUTION_COMMIT_ORPHANED": "TOOL_ERROR",
        "EVOLUTION_PUBLICATION_STOPPED": "LEGACY_BLOCKED",
    }
)

# ORDERED families, consulted only after the exact table above so a specific
# identifier always beats its family (``SHELL_CWD_BLOCKED`` before ``SHELL_``,
# ``RUN_SCRIPT_BLOCKED`` before ``RUN_SCRIPT_``) and before the generic marker
# fallbacks below, exactly as the legacy loop chain ordered its branches. Order
# inside the tuple is load-bearing only where one prefix prefixes another; it is
# kept in the legacy chain's order regardless so the two can be diffed by eye.
_FAMILY_PREFIX_CODES: tuple[tuple[str, str], ...] = (
    ("SHELL_", "SHELL_ERROR"),
    ("RUN_SCRIPT_", "RUN_SCRIPT_ERROR"),
    ("VLM_", "VLM_ERROR"),
    ("INTEGRATE_", "INTEGRATION_BLOCKED"),
    ("WORKSPACE_", "WORKSPACE_BLOCKED"),
    ("ELEVATION_", "ELEVATION_BLOCKED"),
    ("SKILL_STATE_", "SKILL_STATE_WRITE_BLOCKED"),
    ("SKILL_REDIRECT_", "SKILL_PAYLOAD_BLOCKED"),
    ("SKILL_PAYLOAD_ARG_", "SKILL_PAYLOAD_BLOCKED"),
    ("DATA_WRITE_", "DATA_BLOCKED"),
    ("WRITE_FILE_", "WRITE_FILE_BLOCKED"),
    ("EDIT_TEXT_", "EDIT_TEXT_BLOCKED"),
    ("APPLY_PATCH_", "EDIT_OPS_BLOCKED"),
    ("EDIT_BATCH_", "EDIT_OPS_BLOCKED"),
)


def _compose_execute_result(result: str, route_note: str, safety_msg: str) -> str:
    """Assemble the final tool result.

    ALL host notes TRAIL the result (#447 В12/H1). Failure classification reads
    the producer's typed result first and the payload's FIRST line as fallback,
    so neither the auto-route note nor the safety warning may own line 1 — a
    leading SAFETY_WARNING used to reclassify a failed command (or an
    extension's ``{"ok": false}`` answer) as ok on every text-only reader."""
    if route_note:
        result = f"{result}\n\n{route_note}"
    if safety_msg:
        result = f"{result}\n\n{safety_msg}"
    return result


def _structured_failure(text: str) -> bool:
    """Whether a tool's own JSON payload declares the call failed (``ok: false``).

    Deliberately narrow: the payload must be a JSON OBJECT whose top-level ``ok``
    is exactly False. Since #447 H1 host notes TRAIL the payload, so the whole
    text is no longer parseable once a note rides along — the pre-note payload is
    tried as well, which is exactly what a typed producer would have published.
    """
    stripped = text.lstrip()
    if not stripped.startswith("{") or '"ok"' not in stripped:
        return False
    candidates = [stripped]
    head, sep, _tail = stripped.partition(_HOST_NOTE_SEPARATOR)
    if sep:
        candidates.append(head)
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except Exception:  # The compatibility adapter must never break a result.
            continue
        if isinstance(payload, dict) and payload.get("ok") is False:
            return True
    return False


def _classification(code: str, meta: Mapping[str, Any] | None = None) -> tuple[ToolStatus, str, dict[str, Any]]:
    spec = TOOL_CODE_SPECS[code]
    return spec.status, code, dict(meta or {})


def safety_refusal(text: str) -> tuple[ToolStatus, str]:
    """``(status, code)`` of a call ``check_safety`` did not let through: held without a reading, else returned."""
    code = "SAFETY_UNAVAILABLE" if text.startswith("⚠️ SAFETY_UNAVAILABLE") else "SAFETY_RETURNED"
    return TOOL_CODE_SPECS[code].status, code


def _classify_legacy_text(
    text: str,
    *,
    wrapper_depth: int = 0,
) -> tuple[ToolStatus, str, dict[str, Any]]:
    if wrapper_depth >= 4:
        return _classification(
            "LEGACY_TOOL_ERROR",
            {"wrapper_depth_exceeded": True},
        )
    if text.startswith("⚠️ SAFETY_WARNING"):
        # No separator counting: the wrapper reveals whatever it wraps. Counting
        # ``---`` runs in a producer-controlled body turned a legitimate result
        # that merely contains the separator into a safety-provider failure, and
        # the count is a host fact only where the host itself composed the text
        # (``_compose_execute_result_result``), which still asserts it.
        _warning, separator, inner = text.partition(_SAFETY_SEPARATOR)
        if separator:
            status, code, meta = _classify_legacy_text(
                inner,
                wrapper_depth=wrapper_depth + 1,
            )
            if code != "OK":
                return status, code, {**meta, "safety_warning": True}
        return _classification("SAFETY_WARNING")

    if text.startswith("⚠️ SHELL_REGEX_AUTO_CORRECTED"):
        _warning, separator, inner = text.partition("\n")
        if separator:
            status, code, meta = _classify_legacy_text(
                inner,
                wrapper_depth=wrapper_depth + 1,
            )
            if status != "ok":
                return status, code, {**meta, "shell_regex_auto_corrected": True}
        return _classification("SHELL_REGEX_AUTO_CORRECTED")

    if _structured_failure(text):
        return _classification("TOOL_REPORTED_FAILURE")
    if text.startswith("⚠️ CRITICAL SAFETY_VIOLATION"):
        return _classification("SAFETY_VIOLATION")
    if text.startswith(_UNKNOWN_TOOL_PREFIX):
        return _classification("UNKNOWN_TOOL")

    first_line = text.splitlines()[0] if text else ""
    marker = _FIRST_MARKER_RE.match(first_line)
    if marker is None:
        return _classification("OK")
    identifier = marker.group(1)
    exact = _EXACT_IDENTIFIER_CODES.get(identifier)
    if exact is not None:
        return _classification(exact)
    if identifier.startswith("MCP_"):
        if "TIMEOUT" in identifier:
            return _classification("MCP_TIMEOUT")
        if "UNAVAILABLE" in identifier or "NOT_FOUND" in identifier or "DISABLED" in identifier:
            return _classification("MCP_UNAVAILABLE")
        return _classification("MCP_ERROR")
    if identifier.startswith("EXTENSION_"):
        if "TIMEOUT" in identifier:
            return _classification("EXTENSION_TIMEOUT")
        if "UNAVAILABLE" in identifier or "NOT_FOUND" in identifier or "DISABLED" in identifier:
            return _classification("EXTENSION_UNAVAILABLE")
        return _classification("EXTENSION_ERROR")
    for prefix, family_code in _FAMILY_PREFIX_CODES:
        if identifier.startswith(prefix):
            return _classification(family_code)
    if "_TIMEOUT" in identifier:
        return _classification("TOOL_TIMEOUT")
    if "_UNAVAILABLE" in identifier:
        return _classification("LEGACY_UNAVAILABLE")
    if any(part in identifier for part in ("_BLOCKED", "_FORBIDDEN", "_DISALLOWED")):
        return _classification("LEGACY_BLOCKED")
    if "_VIOLATION" in identifier:
        return _classification("LEGACY_VIOLATION")
    if any(part in identifier for part in ("_ERROR", "_FAILED", "_CORRUPT")):
        return _classification("LEGACY_TOOL_ERROR")
    return _classification("LEGACY_WARNING")


class LegacyTextResultAdapter:
    """One compatibility adapter from host-owned legacy text to ``ToolResult``."""

    @classmethod
    def from_text(cls, tool_name: str, text: str) -> ToolResult:
        if not isinstance(text, str):
            text = str(text)
        normalized_name = str(tool_name or "").strip()
        # The name shape is a PROXY for "a provider composed this body", and the
        # unknown-tool sentence is the one text where the proxy is wrong: the
        # registry writes it because the name resolved to no provider at all, so a
        # hallucinated ``ext_``/``mcp_`` name — or one whose extension was
        # unloaded — would otherwise be a nameless success. Owner item A.1 ("a
        # call to a tool that does not exist was never a success") holds for every
        # name shape, and it holds through the ONE chain below, not a second table.
        dynamic_body_untyped = not text.startswith(_UNKNOWN_TOOL_PREFIX) and (
            normalized_name.startswith("ext_")
            or (
                normalized_name.startswith("mcp_")
                and text.startswith(_MCP_RESULT_ENVELOPE_PREFIX)
            )
        )
        if dynamic_body_untyped:
            # A dynamic body still gets the ONE structured self-report read: a
            # provider that answered ``{"ok": false}`` declared its own failure,
            # which is a host-readable fact and not a re-typing of untrusted
            # prose. An MCP body arrives behind the server envelope, so its
            # payload never starts the string and stays untyped by construction.
            if _structured_failure(text):
                return ToolResult(
                    status="error",
                    code="TOOL_REPORTED_FAILURE",
                    text=text,
                    meta={"dynamic_provider": True},
                )
            return ToolResult(
                status="ok",
                code="LEGACY_UNTYPED",
                text=text,
                meta={"dynamic_provider": True},
            )
        status, code, meta = _classify_legacy_text(text)
        return ToolResult(status=status, code=code, text=text, meta=meta)


def _compose_execute_result_result(
    tool_name: str,
    base: str | ToolResult,
    route_note: str,
    safety_msg: str,
) -> ToolResult:
    """Compose host-owned annotations without re-adapting a typed base result."""

    base_result = (
        base
        if isinstance(base, ToolResult)
        else LegacyTextResultAdapter.from_text(tool_name, base)
    )
    text = _compose_execute_result(base_result.text, route_note, safety_msg)
    notes = tuple(note for note in (route_note, safety_msg) if note)
    source = {
        "producer_text": (
            base_result.producer_text if base_result.producer_text is not None
            else base_result.text if notes else None
        ),
        "host_annotations": base_result.host_annotations + notes,
    }
    meta = dict(base_result.meta)
    if route_note:
        meta["route_note"] = True
    if getattr(safety_msg, "overridden", False):  # a typed fact the work's outcome reads, never parsed from the note
        meta["safety_overridden"] = True
    # ``ambiguous_safety_wrapper`` retired with the leading wrapper (#447 H1):
    # the host no longer inserts a ``---`` separator around the payload, so a
    # separator in the composed text is the producer's own markdown rule and
    # carries no ambiguity about who wrapped whom. Which notes rode along stays
    # disclosed by the existing ``route_note``/``safety_warning`` host facts —
    # their TEXT is in the result itself and does not enter the bounded host
    # meta reserve (a full warning would blow the 256-byte ceiling).
    if not safety_msg:
        return ToolResult(
            status=base_result.status,
            code=base_result.code,
            text=text,
            meta=meta,
            **source,
        )
    if base_result.code == "OK":
        return ToolResult(
            status="ok",
            code="SAFETY_WARNING",
            text=text,
            meta=meta,
            **source,
        )
    meta["safety_warning"] = True
    return ToolResult(
        status=base_result.status,
        code=base_result.code,
        text=text,
        meta=meta,
        **source,
    )
