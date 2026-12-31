"""Compare the classifier with the retired loop pair, except owner-approved deltas.

The oracle is the OLD pair's golden answers from ``GOLDEN_SOURCE_SHA``.
An unapproved divergence fails; an approved delta that no longer fires also fails,
so obsolete exceptions cannot survive silently.
"""

from __future__ import annotations

import base64
import json
import pathlib
from types import MappingProxyType
from typing import Mapping, NamedTuple

import pytest

from ouroboros._outcome_tool_errors import (
    _BLOCKING_TOOL_STATUSES,
    _NON_BLOCKING_READONLY_BLOCK_STATUSES,
    _NON_BLOCKING_RECOVERABLE_STATUSES,
    _NON_EFFECT_OBSERVATION_STATUSES,
    _OK_TOOL_STATUSES,
    _POLICY_DENIAL_STATUSES,
    _UNPARTITIONED_BUCKETS,
)
from ouroboros.loop_tool_execution import _typed_execution_failure, _typed_result_metadata
from ouroboros.tools.tool_result import TOOL_CODE_SPECS, LegacyTextResultAdapter
from tests.tool_classification_corpus import (
    Case,
    GOLDEN_SOURCE_SHA,
    _MARKER_RE,
    build_corpus,
    harvest_producers,
    typed_result,
)
from tests.body_candidate_support import make_ctx
from tests.test_packaged_installation import package  # noqa: F401  (fixtures)
from tests.test_skill_install_checks import registry_release  # noqa: F401  (fixtures)
from tests.test_scratchpad_fold import install as scratchpad_install  # noqa: F401  (fixtures)

GOLDEN_PATH = pathlib.Path(__file__).resolve().parent / "fixtures" / "legacy_tool_classification_0f715831.json"


@pytest.fixture(scope="session")
def producer_harvest():
    # Rebuilt from this candidate in each pytest process; no persisted index.
    return harvest_producers()


@pytest.fixture(scope="session")
def classification_corpus(producer_harvest):
    return build_corpus(producers=producer_harvest)


class Delta(NamedTuple):
    old_is_error: bool
    old_status: str
    new_is_error: bool
    new_status: str
    owner_item: str
    reason: str


# Every entry traces to a numbered item of the delta list the owner approved
# (batch #3 answer 1=A, batch #4 answers 1-3). Nothing else may differ.
APPROVED_DELTAS: Mapping[str, Delta] = MappingProxyType({
    # G2 lane C / owner issue #1657: source-backed effective-outcome repairs.
    # Historical golden answers stay intact; only these live answers move.
    "SEND_LINKS_NO_CHAT": Delta(False, "ok", True, "unavailable", "A.1657", "no active chat exists for the requested delivery"),
    "ESCALATE_PARENT_SETTLED": Delta(False, "ok", True, "unavailable", "A.1657", "no live ancestor can receive the escalation"),
    "ESCALATE_UNWRITTEN": Delta(False, "ok", True, "error", "A.1657", "the attempted parent mailbox write did not persist"),
    "FILE_TOO_LARGE": Delta(False, "ok", True, "argument_error", "A.1657", "media input exceeds the admitted file limit before extraction"),
    "SKILL_EXEC_EXTENSION": Delta(False, "ok", True, "argument_error", "A.1657", "an extension cannot run through the skill subprocess interface"),
    "SKILL_EXEC_GRANT_REQUIRED": Delta(False, "ok", True, "blocked", "A.1657", "required skill grants are absent before process submission"),
    "SKILL_EXEC_ARGV_TOO_LARGE": Delta(False, "ok", True, "argument_error", "A.1657", "oversized argv is refused before process submission"),
    "SKILL_EXEC_OVERFLOW": Delta(False, "ok", True, "error", "A.1657", "the process exceeded output limits and was killed; earlier effects remain"),
    "SKILL_REPAIR_STALE": Delta(False, "ok", True, "blocked", "A.1657", "the repair admission no longer authorizes writes to these bytes"),
    "SERVICE_ALREADY_RUNNING": Delta(False, "ok", True, "blocked", "A.1657", "the requested start is refused; the existing process keeps its custody"),
    "CHERRY_PICK_CONFLICT": Delta(False, "ok", True, "error", "A.1657", "a requested cherry-pick failed; earlier applied commits remain"),
    "RESTORE_PARTIAL": Delta(False, "ok", True, "error", "A.1657", "checkout succeeded but cleanup failed; tracked changes remain discarded"),
    "EVOLUTION_AUTHORITY_REVOKED": Delta(False, "ok", True, "blocked", "A.1657", "campaign authority no longer permits the next commit stage"),
    "EVOLUTION_COMMIT_ORPHANED": Delta(False, "ok", True, "error", "A.1657", "the local commit exists but its authority receipt could not be recorded"),
    "EVOLUTION_PUBLICATION_STOPPED": Delta(False, "ok", True, "blocked", "A.1657", "authority revoked publication after a retained local commit; containment failure is separately typed"),
    # v7next F3.1 note: the reference table also carried rows for producers this
    # lane did NOT cut over (the in-place core.py rows 2083-2086 — room writes,
    # forward_to_worker, memory REJECTED — and the control_routing/control_runtime
    # rows: swarm scope, steer/routing receipts, task-cancel pending). Their rows
    # were deleted per this test's own unfired-rows rule and RETURN with those
    # producers' cutover.
    "ACCESS_DENIED": Delta(False, "ok", True, "blocked", "A.4", "an access denial recorded as success is the worst under-reporting"),
    "ACTING_SUBAGENT_TOOL_NOT_GRANTED": Delta(False, "ok", True, "blocked", "A.4", "an ungranted tool for the acting subagent is a denial"),
    # Owner 2026-11-12, audit 08-11.11 item 8 ("п.8: брать" — the undeclared-output reminder stops being a
    # refusal): the note rides a finished command, so the call is no error. The typed producer and the
    # retired marker-first text keep the note's own bucket; behind an autocorrect line that retired text
    # reads as the autocorrected success it was, as every trailing note of a shell result does.
    "ARTIFACT_OUTPUT_UNDECLARED": Delta(True, "artifact_output_undeclared", False, "artifact_output_undeclared", "A.audit1111-8", "a note on a finished command is no refusal; its bucket stays readable"),
    "shape:shell_undeclared": Delta(True, "artifact_output_undeclared", False, "artifact_output_undeclared", "A.audit1111-8", "a note on a finished command is no refusal; its bucket stays readable"),
    "edge:autocorrect_undeclared": Delta(True, "artifact_output_undeclared", False, "ok_autocorrected", "A.audit1111-8", "the autocorrected success carries the note in its text, like its other trailing notes"),
    "CANCEL_INTENT_PROJECTION_CORRUPT": Delta(False, "ok", True, "error", "A.5", "a corrupted cancel projection is an error, not a success"),
    "CAPABILITY_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "CHILD_RESULT_LINEAGE_FORBIDDEN": Delta(False, "ok", True, "blocked", "A.4", "a refused child-result lineage is a denial"),
    "COGNITIVE_TOOL_REQUIRED": Delta(True, "cognitive_tool_required", False, "ok", "A.11", "owner batch #4: the cognitive redirect is a hint, the error flag is removed"),
    # This tree's post-cutoff producers emit four more *_UNAVAILABLE identifiers
    # the reference corpus never saw; each is the same A.18 move (the generic
    # `_UNAVAILABLE` marker keeps its own status instead of the coarse error).
    "REVIEW_BINDING_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "REVIEW_STATE_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "SAFETY_UNAVAILABLE": Delta(True, "error", True, "safety_unavailable", "A.18",
                                "a missing Safety reading gets its own status name: no failure, named on the card"),
    "SUBAGENT_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "EXTRACT_VIDEO_FRAMES_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "GH_TARGET_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "GIT_BRANCH_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "GH_TIMEOUT": Delta(False, "ok", True, "timeout", "A.2", "an expired GitHub operation is a timeout, not a success"),
    "GIT_ERROR": Delta(False, "error", False, "git_error", "A.17", "the version-control refusal gets its own bucket; is_error is unchanged"),
    "INVALID_ARG": Delta(False, "ok", True, "argument_error", "A.6", "a bad pull-request argument is an error, not a success"),
    "MANAGED_UPDATE_STATE_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "MCP_DISABLED": Delta(False, "ok", True, "unavailable", "A.3", "an MCP provider that is off is unavailable, not a success"),
    "MCP_TOOL_DISALLOWED": Delta(False, "ok", True, "blocked", "A.3", "an MCP tool refused by policy is a denial, not a success"),
    "MCP_TOOL_ERROR": Delta(True, "error", True, "mcp_error", "A.17", "the MCP error gets its own bucket, homed to the blocking partition"),
    # Owner decision on #1262 (item 3): a name the current MCP catalog does not list
    # is the caller's unknown tool, not a provider outage; a known disabled server
    # or an unlisted catalog keeps `unavailable` (MCP_DISABLED, MCP_CATALOG_UNAVAILABLE).
    "MCP_TOOL_NOT_FOUND": Delta(False, "ok", True, "unknown_tool", "A.1262.3", "a name absent from the MCP catalog is an unknown tool, not a success and not an outage"),
    "MCP_TOOL_TIMEOUT": Delta(False, "ok", True, "timeout", "A.3", "an expired MCP call is a timeout, not a success"),
    "MUTATIVE_SUBAGENTS_DISABLED": Delta(False, "ok", True, "blocked", "A.4", "a disabled mutative subagent is a denial"),
    "OCR_PDF_SCANNED_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "OCR_PDF_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "PYTHON_INTERPRETER_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "REVIEW_BLOCKED": Delta(False, "blocked", False, "review_blocked", "A.17", "the review refusal gets its own bucket; is_error is unchanged"),
    "SKILLS_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "SKILL_EXEC_TIMEOUT": Delta(False, "ok", True, "timeout", "A.2", "an expired skill run is a timeout, not a success"),
    "TASK_FORBIDDEN": Delta(False, "ok", True, "blocked", "A.4", "a forbidden task surface is a denial"),
    "TOOL_ARG_ERROR": Delta(True, "error", True, "argument_error", "A.17", "the argument error gets its own bucket, homed to the blocking partition"),
    "VIEW_IMAGE_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "YOUTUBE_TRANSCRIPT_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "body:empty": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "body:list": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "body:nested_only": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "body:prose": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "body:string_false": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "body:true": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "compose:exit:route+safety": Delta(False, "ok", True, "non_zero_exit", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:exit:safety": Delta(False, "ok", True, "non_zero_exit", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:integrate:route+safety": Delta(False, "ok", True, "integration_blocked", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:integrate:safety": Delta(False, "ok", True, "integration_blocked", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:protected:route+safety": Delta(False, "ok", True, "protected_blocked", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:protected:safety": Delta(False, "ok", True, "protected_blocked", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:reported:safety": Delta(False, "ok", True, "tool_reported_failure", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:timeout:route+safety": Delta(False, "ok", True, "timeout", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:timeout:safety": Delta(False, "ok", True, "timeout", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:violation:route+safety": Delta(False, "ok", True, "safety_violation", "A.7", "the safety wrapper no longer masks what it wraps"),
    "compose:violation:safety": Delta(False, "ok", True, "safety_violation", "A.7", "the safety wrapper no longer masks what it wraps"),
    "edge:autocorrect_line2": Delta(True, "shell_error", True, "non_zero_exit", "A.13", "the wrapper body is classified by its own first line, so the exit error is named precisely"),
    "edge:autocorrect_line3": Delta(True, "shell_error", False, "ok_autocorrected", "A.13", "the loop's whole-remainder scan matched a marker three lines down; the body's first line governs"),
    "edge:safety_inner_block": Delta(False, "ok", True, "resource_policy_blocked", "A.7", "the safety wrapper no longer masks what it wraps"),
    "edge:unknown_tool": Delta(False, "ok", True, "unknown_tool", "A.1", "a call to a tool that does not exist was never a success"),
    "envelope:empty": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "envelope:false": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "envelope:false_indented": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "envelope:list": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "envelope:nested_only": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "envelope:prose": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "envelope:string_false": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "envelope:true": Delta(False, "ok", False, "untyped", "A.17", "a dynamic provider body is untyped rather than assumed ok; is_error is unchanged"),
    "native:ACCESS_BLOCKED:ACTING_SUBAGENT_TOOL_NOT_GRANTED": Delta(False, "ok", True, "blocked", "A.4", "same denial through its native code"),
    # Same shape again: the `MUTATIVE_SUBAGENTS_DISABLED` identifier is already
    # approved above under A.4, and the two subagent-constraint guards in
    # `control_scheduling` now publish the code the adapter already assigned to
    # their text. The golden is the RETIRED LOOP, so the same answer reached
    # through the producer's own code shows up as a second row.
    "native:ACCESS_BLOCKED:MUTATIVE_SUBAGENTS_DISABLED": Delta(False, "ok", True, "blocked", "A.4", "same denial as the MUTATIVE_SUBAGENTS_DISABLED identifier row, through the native code the subagent-constraint guards publish"),
    "native:ACCESS_BLOCKED:MANAGED_UPDATE_IN_PROGRESS": Delta(False, "ok", True, "blocked", "A.4", "the managed-update denial is an access block its text never marked"),
    "native:CAPABILITY_UNAVAILABLE:CAPABILITY_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "native:CAPABILITY_UNAVAILABLE:MANAGED_UPDATE_STATE_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    "native:CAPABILITY_UNAVAILABLE:PYTHON_INTERPRETER_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.18", "unavailability gets its own status name; the report bucket is unchanged"),
    # Not a new owner decision: the identical move is already approved above for the
    # `TOOL_ARG_ERROR` identifier, and the root-argument refusal in
    # `core_file_tools._access_or_block` now publishes the code the adapter already
    # assigned to its text. The golden is the RETIRED LOOP, so reaching the same
    # answer through the producer's own code shows up as a second row.
    "native:TOOL_ARG_ERROR:TOOL_ARG_ERROR": Delta(True, "error", True, "argument_error", "A.17", "same bucket as the TOOL_ARG_ERROR identifier row, through the native code the read/list/write/edit/search root guard publishes"),
    # GitHub target refusals use the existing argument-error contract (A.6).
    # The retired text classifier considered both warnings successful; the
    # publisher now supplies the typed refusal while preserving the message.
    "native:TOOL_ARG_ERROR:GH_TARGET_INVALID": Delta(False, "ok", True, "argument_error", "A.6", "an invalid repo argument prevents the GitHub operation; the typed result must report that refusal"),
    "native:TOOL_ARG_ERROR:GH_TARGET_REQUIRED": Delta(False, "ok", True, "argument_error", "A.6", "a missing repo argument in a fileless Project prevents the GitHub operation; the typed result must report that refusal"),
    # Same shape, same reason: `TASK_FORBIDDEN` is already approved above under A.4,
    # and `forward_to_worker` now publishes the code the adapter gave that text.
    # Owner batch #10 item 2 (A.20): refusing a write because the room's files belong
    # to a promoted task is a policy denial, and it is answered by the tool whose
    # family the caller asked for, so each surface keeps its own bucket.
    # Owner batch #10 item 3 (A.20): forward_to_worker reported `ok` for every message
    # it did NOT deliver. A worker that is gone or finished is an unavailable target;
    # a worker being torn down refuses by policy. TASK_FORBIDDEN was already blocked.
    # Owner item A.21 (batch #13): the control tools reported `ok` for routing they
    # REFUSED or could not confirm. A rejected admission, a steer the supervisor
    # declined and a Swarm scope denial are policy denials; an unconfirmed receipt
    # is exactly the `unavailable` it describes, because the work may or may not
    # exist and the caller must not report it as done. Every sentence is unchanged.
    # A.21, the memory writers: `REJECTED` ends in none of the suffixes the family
    # chain reads, so a scratchpad or identity write that was refused for a
    # malformed argument reported ok — the one answer that tells the caller its
    # arguments were fine.
    "shape:cognitive_redirect": Delta(True, "cognitive_tool_required", False, "ok", "A.11", "owner batch #4, through the native producer"),
    "shape:ephemeral_turn_denial": Delta(False, "ok", True, "blocked", "A.4",
        "the decision-turn denial is an access block its own first line never marked"),
    "shape:executor_crash": Delta(True, "error", True, "executor_error", "A.17", "the executor crash gets its own bucket, homed to the blocking partition"),
    "shape:git_error_untyped_text": Delta(False, "ok", False, "git_error", "A.17", "the version-control refusal keeps its own bucket even when its unmarked text read as ok to the retired text chain"),
    "shape:mcp_provider_error": Delta(False, "ok", True, "mcp_error", "A.3",
        "the provider error was already typed; only the status beside it said success"),
    "shape:review_blocked_untyped_text": Delta(False, "ok", False, "review_blocked", "A.17", "the review refusal keeps its own bucket even when its unmarked text read as ok to the retired text chain"),
    # Producers whose TEXT IS ASSEMBLED AT RUNTIME. The static harvest pairs a code
    # with a first line only when that line is a literal, so until the shapes below
    # entered the corpus these eight status changes were real and invisible: the
    # differential could not have failed on them, and neither could a mutation that
    # moved one of these codes to another status.
    "shape:extension_handler_error": Delta(True, "error", True, "extension_error", "A.17", "the extension error gets its own bucket, homed to the blocking partition"),
    "shape:extension_async_timeout": Delta(True, "error", True, "timeout", "A.18", "an expired extension handler is named a timeout; the report bucket is unchanged"),
    "shape:extension_not_live": Delta(True, "error", True, "unavailable", "A.18", "an extension that may not dispatch is unavailable; the report bucket is unchanged"),
    "shape:mcp_disabled": Delta(False, "ok", True, "unavailable", "A.3", "same fix as MCP_DISABLED, through the native code the provider publishes"),
    "shape:mcp_tool_not_found": Delta(False, "ok", True, "unknown_tool", "A.1262.3", "same fix as MCP_TOOL_NOT_FOUND, through the native code the provider publishes"),
    "shape:mcp_transport_timeout": Delta(False, "ok", True, "timeout", "A.3", "same fix as MCP_TOOL_TIMEOUT, through the native code the provider publishes"),
    "shape:unknown_tool_extension_down": Delta(False, "ok", True, "unavailable", "A.1",
        "a call to a tool whose extension is not live was never a success; the registry publishes the more precise `unavailable` rather than `unknown_tool`"),
    "shape:binding_arg_error": Delta(True, "error", True, "argument_error", "A.17", "same bucket as TOOL_ARG_ERROR, through the interpolated binding-error text"),
    # Owner batch #10 item 1 (A.20): a media delivery that queued NOTHING reported
    # `ok` on both axes, because its refusal sentence has no identifier for the
    # adapter to key on. The three surfaces now name the failure themselves.
    "shape:send_photo_no_chat": Delta(False, "ok", True, "unavailable", "A.20", "no owner chat to deliver into is an unavailable surface, not a sent photo"),
    "shape:send_video_no_chat": Delta(False, "ok", True, "unavailable", "A.20", "no owner chat to deliver into is an unavailable surface, not a sent video"),
    "shape:send_file_no_chat": Delta(False, "ok", True, "unavailable", "A.20", "no owner chat to deliver into is an unavailable surface, not a sent file"),
    "shape:send_photo_read_failure": Delta(False, "ok", True, "error", "A.20", "an image the tool could not read was never delivered"),
    "shape:send_photo_empty_payload": Delta(False, "ok", True, "error", "A.20", "an empty payload was never delivered"),
    "shape:send_video_missing_file": Delta(False, "ok", True, "error", "A.20", "a missing video file was never delivered"),
    "shape:send_file_missing_argument": Delta(False, "ok", True, "error", "A.20", "a call with no file_path delivered nothing"),
    # A.21 control refusals stop reporting ok. These four sentences are the ones no
    # harvest can reach: the two promotion receipts carry no warning marker for the
    # identifier scan, and the two project-routing receipts reach their result
    # through the swarm-handoff latch, so no (code, first line) pair exists either.
    # A.21 continued, 14.09 receipt incident: these four rows used to be answered by
    # the code the corpus DECLARED for them, and the declared codes were invented —
    # every one of these producers returns a plain string. Classified for real, the
    # family lands in `tool_reported_failure` beside the steer receipts below: the
    # agent SEES the refusal, and the host's "no" does not degrade execution health.
    # The retired pair answers a `⚠️ X_REJECTED` / `⚠️ X_UNCONFIRMED` first line the
    # same generic ok it gave the markerless promotion sentences (the route rows,
    # which carried the marker at capture time, hold that evidence), so the recorded
    # golden answers still describe the promotion texts that now carry the marker.
    "shape:promote_rejected": Delta(False, "ok", True, "tool_reported_failure", "A.21", "a promotion the supervisor refused created no task"),
    "shape:promote_unconfirmed": Delta(False, "ok", True, "tool_reported_failure", "A.21", "an unconfirmed admission must not be reported as a created task"),
    "shape:route_rejected": Delta(False, "ok", True, "tool_reported_failure", "A.21", "a project route the supervisor refused scheduled nothing"),
    "shape:route_unconfirmed": Delta(False, "ok", True, "tool_reported_failure", "A.21", "an unconfirmed project route must not be reported as routed"),
    # A.21 across the remaining control leaves. Same blindness as above: a
    # markerless sentence, or one that reaches its result through a helper the
    # publication wraps, has no (code, first line) pair to harvest.
    "shape:deep_self_review_unavailable": Delta(False, "ok", True, "unavailable", "A.21", "a deep self-review nobody can run is an unavailable capability, not a queued review"),
    "shape:scratchpad_legacy_upgrade": Delta(False, "ok", True, "blocked", "A.21", "a scratchpad that needs a manual upgrade refused the append"),
    "shape:proactive_message_no_chat": Delta(False, "ok", True, "argument_error", "A.21", "no chat to deliver into means nothing was queued"),
    "shape:proactive_message_empty": Delta(False, "ok", True, "argument_error", "A.21", "an empty message was never queued"),
    "shape:switch_model_unknown": Delta(False, "ok", True, "argument_error", "A.21", "an unknown model name switched nothing"),
    "shape:subtask_depth_limit": Delta(False, "ok", True, "resource_constraint_blocked", "A.21", "a child beyond the depth limit was never scheduled; the limit is the constraint"),
    "shape:subagent_capability_mismatch": Delta(False, "ok", True, "argument_error", "A.21", "a profile that cannot satisfy the declared capabilities scheduled no child"),
    "shape:task_result_unknown_id": Delta(False, "ok", True, "unavailable", "A.21", "an id this tree never registered has no result to read"),
    # Owner item A.22 — owner decision 2026-08-19 ("B": schedule_followup publishes
    # native typed ToolResult; golden/corpus regeneration sanctioned). The adopted
    # one-shot follow-up tool reported `ok` for every registration it REFUSED,
    # because its sentences carry no identifier the adapter can key on: the same
    # defect as A.21, on the tool that mints FUTURE ROOT TASKS, where "registered"
    # and "refused" reading alike is the most expensive confusion in the family —
    # an agent told to wait for an instant that will never come. The producer names
    # each failure itself; every sentence is byte-identical.
    "shape:followup_subagent_refused": Delta(False, "ok", True, "blocked", "A.22", "a delegated subagent may not mint future root tasks; the denial was reported as a registration"),
    "shape:followup_task_id_required": Delta(False, "ok", True, "unavailable", "A.22", "no real task to own the durable record is an unavailable surface, not a scheduled follow-up"),
    "shape:followup_run_at_invalid": Delta(False, "ok", True, "argument_error", "A.22", "an unparseable run_at scheduled nothing"),
    "shape:followup_objective_required": Delta(False, "ok", True, "argument_error", "A.22", "an empty objective scheduled nothing"),
    "shape:followup_text_too_long": Delta(False, "ok", True, "argument_error", "A.22", "an over-limit objective or context is refused whole — never truncated, never scheduled"),
    "shape:followup_data_root_unresolved": Delta(False, "ok", True, "error", "A.22", "a drive root that could not be resolved wrote no record"),
    "shape:followup_persist_failed": Delta(False, "ok", True, "error", "A.22", "a follow-up the table refused to store does not exist"),
    # A.23 — F6 rolling upstream sync (drift b9f7597f..8d13373b). Upstream's #440
    # fix-forward added both browser markers to its failure-prefix table; the
    # typed organ lands the same judgment as exact identifier codes. The golden
    # tree predates the markers entirely, so its answer is the generic ok.
    "BROWSER_SESSION_RETIRED": Delta(False, "ok", True, "timeout", "A.23", "an abandoned call's void result is the call's own timeout, never content"),
    "BROWSER_BACKLOG_RETIRED_SESSIONS": Delta(False, "ok", True, "unavailable", "A.23", "the hung-session backlog refusal is browser unavailability, not a successful page read"),
    # A.23 — the escalate verb landed with the F6 sync; its route-down refusal
    # carries the `_UNAVAILABLE` marker, which the typed chain names as the
    # unavailability it is (the retired pair collapsed it into generic error).
    "ESCALATE_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.23", "an escalation route that cannot accept the question is an unavailable surface; error hid the retriable class"),
    # A.24 — F6 rolling upstream sync #2 (drift 8d13373b..f3fbfdbb, #447 H1/В12).
    # A structured `{"ok": false}` answer behind an appended host note used to
    # read as SUCCESS: the retired pair json.loads()-ed the WHOLE composed text,
    # which a trailing note makes unparseable. The composed payload is recovered
    # before parsing now, so the tool's own self-report is believed again — the
    # same defect class the 329 OSWorld rows measured, on the composition seam.
    "compose:reported:route": Delta(False, "ok", True, "tool_reported_failure", "A.24", "a tool that reported its own failure is a failure, even behind an appended host note"),
    "compose:reported:route+safety": Delta(False, "ok", True, "tool_reported_failure", "A.24", "a tool that reported its own failure is a failure, even behind two appended host notes"),
    # A.25 — cross-focus publication refusals.  The retired text chain only
    # recognized the generic *_UNAVAILABLE suffix; stale/liveness names were
    # warnings, while a TOOL_ prefix was still a generic execution failure.  The one identifier register now recovers
    # the producer's substrate/policy split as typed results: an unavailable
    # target or projection is policy-denied availability, while a stale or
    # unauthorized publication is an explicit policy block.
    "FOCUS_PROJECTION_UNAVAILABLE": Delta(True, "error", True, "unavailable", "A.25", "a direct focus projection the host cannot accept is unavailable, not a generic execution error"),
    "FOCUS_TASK_NOT_LIVE": Delta(False, "ok", True, "unavailable", "A.25", "a focus update for a settled task has no live publication target"),
    "FOCUS_STALE": Delta(False, "ok", True, "blocked", "A.25", "a newer focus wins the CAS and blocks the stale publication"),
    "TOOL_FORBIDDEN": Delta(True, "error", True, "blocked", "A.25", "an unauthorized project/focus operation is a policy denial, not a generic tool failure"),
    # Owner's recovered transport WORK-ORDER B7 / #744: these producers now
    # publish existing codes for known refusals. No text-adapter policy changed.
    "native:LEGACY_BLOCKED:CHILD_RESULT_STALE": Delta(False, "ok", True, "blocked", "A.B7", "join_ledger refuses a disposition when the inspected child result changed"),
    "native:LEGACY_BLOCKED:TASK_CANCEL_PENDING": Delta(False, "ok", True, "blocked", "A.B7", "forward_to_worker refuses a new steering write during cancellation"),
    "native:LEGACY_BLOCKED:TASK_NOT_ACTIVE": Delta(False, "ok", True, "blocked", "A.B7", "forward_to_worker refuses delivery to a task that is not running"),
    "native:LEGACY_UNAVAILABLE:CHILD_RESULT_STALE": Delta(False, "ok", True, "unavailable", "A.B7", "join_ledger has no current child result to bind, unlike a changed result's policy denial"),
    "native:LEGACY_UNAVAILABLE:TASK_NOT_FOUND": Delta(False, "ok", True, "unavailable", "A.B7", "forward_to_worker has no registered target for this task id"),
    "native:TOOL_ARG_ERROR:CHILD_RESULT_DISPOSITION_INVALID": Delta(False, "ok", True, "argument_error", "A.B7", "join_ledger rejects malformed disposition arguments before recording them"),
    # Owner item I23: a typed refusal must be recorded as a refusal, not as ok.
    # The single form already publishes the typed argument error above; the batch
    # envelope, the per-entry rejections and the ledger-append path return the
    # same sentence as a PLAIN STRING, so only the identifier table reaches them
    # (and the stored traces of every past refusal). The register is BY CODE, so
    # one row covers all four producers. CHILD_RESULT_DISPOSITION_PARTIAL keeps
    # its warning: those entries did record.
    "CHILD_RESULT_DISPOSITION_INVALID": Delta(False, "ok", True, "argument_error", "A.I23", "a disposition the ledger refused to record is an argument error, not a success"),
    # The refused steer is the owner's own answer (batch #3, 6g = A): the agent
    # SEES the refusal (is_error, and the policy-denial bucket tool_reported_failure
    # already routes to), while the execution health axis stays undegraded because
    # the refusal is not the agent's failure. Nothing new is declared: that status
    # has been a non-failure for the ledger since v6.83.0. The one-bubble change
    # deleted the text producers behind STEER_*, ROUTE_*, ROUTING_UNCONFIRMED,
    # NEEDS_MANUAL_TARGET and the routing AUTHORITY_SOURCE_UNAVAILABLE (route_to_project,
    # the manual-target picker, predecessor selection); their rows went with them per
    # the unfired-rows rule. tell_task publishes its refusals natively
    # (tests/test_control_native_results.py), and tool_result.py keeps the identifier
    # register for stored traces.
    "native:TOOL_ARG_ERROR:ERROR": Delta(False, "ok", True, "argument_error", "A.B7", "both commit entry points reject an empty commit message before attempting a commit"),
    "native:TOOL_ARG_ERROR:REJECTED": Delta(False, "ok", True, "argument_error", "A.B7", "scratchpad and identity writers reject empty or malformed content before writing"),
    "native:TOOL_ERROR:TASK_MESSAGE_UNWRITTEN": Delta(False, "ok", True, "error", "A.B7", "forward_to_worker failed to persist the requested message"),
})

# Deltas the classifier WOULD produce for which no producer exists, recorded so a
# later reader can tell "checked, unreachable" from "missed". Neither can appear in
# APPROVED_DELTAS: that table fails on rows that do not fire, and these cannot fire.
_DELTAS_WITHOUT_A_PRODUCER: Mapping[str, str] = MappingProxyType({
    "SKILL_PAYLOAD_CONTROL_BLOCKED": (
        "would move (is_error=True, skill_payload_control_blocked) -> (is_error=True, "
        "blocked). The retired loop branch was its only mention; no producer emits "
        "the identifier, so the corpus harvest never sees it and the generic "
        "`_BLOCKED` marker would answer if one ever did."
    ),
    "four nested SAFETY_WARNING wrappers": (
        "would move ok -> error (LEGACY_TOOL_ERROR, wrapper_depth_exceeded). The "
        "composer wraps at most once, so a body reaching depth four is a producer "
        "quoting the wrapper's own text at itself, not a runtime shape."
    ),
})


def _golden() -> dict[str, dict]:
    payload = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert payload["source_sha"] == GOLDEN_SOURCE_SHA, "golden was captured from another tree"
    return payload["entries"]


# New producer contracts have no historical answer: the recorded old SHA is
# unavailable. Keep the historical corpus intact and assert the new observed
# outcome explicitly rather than manufacture old evidence (04-AGENCY S1/S3).
CURRENT_PRODUCER_CONTRACTS = {"WORLD_SIZE_NOTICE": (False, "ok"),  # the map's size notice rides a successful update_world
    # workpad_write: a blind overwrite of a version this task did not write landed; its receipt rides LEGACY_WARNING (ok,
    # not OK), so a finishing turn reads it (memory_texts.write_text).
    "BLIND_OVERWRITE": (False, "ok"),
    # run_command: Git could not list the folder's changed files, a note at the end of a result whose command did run.
    "CHANGED_FILES_UNKNOWN": (False, "ok"),
    # check_safety: a flagged call returns before any effect with its own status (no failure of the tool); a call let
    # through without a new reading trails the tool's own result with a note, so the note alone reads ok.
    "SAFETY_RETURNED": (True, "safety_returned"),
    "SAFETY_NOTE": (False, "ok"),
    # read_archive: a file that is no ZIP, a folder, an encrypted member or a compression the reader does not decode is
    # named without reading anything, as the PDF reader's own UNAVAILABLE notices are; a damaged member fails the read.
    "ARCHIVE_UNAVAILABLE": (True, "unavailable"),
    "ARCHIVE_MEMBER_UNAVAILABLE": (True, "unavailable"),
    "ARCHIVE_READ_FAILED": (True, "error"),
    # edit_text, edit_batch and apply_patch whose first write the disk refused: nothing of the call landed. An execution
    # failure like its sibling EDIT_OPS_PARTIAL_WRITE_FAILED, never a refusal of the arguments.
    "EDIT_OPS_WRITE_FAILED": (True, "error"),
    # previous_versions.py: what a person's file held could not be kept, so the file tool changed nothing (the disk's
    # answer again); on Cyber Pro and for a command the work went on, and a line in its result says so.
    "PREVIOUS_VERSION_ERROR": (True, "error"),
    "PREVIOUS_VERSION_NOT_KEPT": (False, "ok"),
    # mcp_oauth: a remote MCP server that needs the owner's sign-in ran nothing; the substrate cannot serve the call yet.
    "MCP_AUTH_REQUIRED": (True, "unavailable"),
    # start_task / schedule_followup / manage_schedules: owner_words not found verbatim in my human's words that reached
    # this run; nothing started. Every producer publishes the native argument refusal; the bare text is new to the pair.
    "OWNER_WORDS_UNVERIFIED": (False, "ok"),
    "native:TOOL_ARG_ERROR:OWNER_WORDS_UNVERIFIED": (True, "argument_error"),
    # A readable diff with escaped Git output is still successful; the original Git failure, if any, keeps its own code.
    "OUTPUT_NOT_UTF8": (False, "ok"),
    # registry_core: a helper with no grant for a protected path is refused before any effect; the native code says what
    # the words say, as the older refusals of a protected path do by their words alone.
    "CORE_PROTECTION_BLOCKED": (True, "protected_blocked"),
    # Staging was refused before any effect; the producer must publish that refusal, not a successful warning.
    "GIT_INDEX_OUTSIDE_SELECTION_BLOCKED": (True, "blocked"),
    # #5180: a new wave over staged entries whose working files differ is refused at $0 before any effect; the
    # producer publishes that refusal as blocked, never as a successful warning.
    "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED": (True, "blocked"),
    # commit_reviewed refused to switch branches under a staged merge (a checkout would drop it); nothing changed.
    "GIT_MERGE_IN_PROGRESS_BLOCKED": (True, "blocked"),
    # The new retained-review selection guard refuses a changed subject before dispatch or Git; no old answer exists.
    "REVIEW_SELECTION_CHANGED_BLOCKED": (True, "blocked"),
    # tools/tool_discovery.py `enable_tools`: a load none of which fits the route's schema ceiling;
    # the retired pair never saw it. A physical resource refusal: nothing loaded, every tool stays callable.
    "TOOL_SCHEMA_LIMIT": (True, "resource_constraint_blocked"),
    # D1 per-target mutation custody: the existing INTEGRATE_ family reports a
    # busy target as a substrate refusal; no historical answer is fabricated.
    "INTEGRATE_DELEGATED_TARGET_BUSY": (True, "integration_blocked"),
    # #2889: a target another git step holds is no conflict: nothing applied, no verdict recorded, the result kept; an
    # INTEGRATE_ refusal like its family, which the retired pair never saw.
    "INTEGRATE_NOT_STARTED": (True, "integration_blocked"),
    # #2795 schedule_followup destination refusals and #2889 commit_reviewed author-continuation refusals: bare
    # warnings the retired pair never saw (nothing was scheduled, staged or committed; the text says so).
    "FOLLOWUP_DESTINATION_OWNER": (False, "ok"),
    "FOLLOWUP_DESTINATION_REQUIRED": (False, "ok"),
    "REVIEW_AUTHOR_CONTINUATION_INVALID": (False, "ok"),
    # integrate_subagent_patch decision='accept' on a non-shared result: refused before any
    # effect, an INTEGRATE_ refusal like its family; the retired pair never saw the decision.
    "INTEGRATE_ACCEPT_UNSUPPORTED": (True, "integration_blocked"),
    # Q: the bare warning is legacy ok; the native error keeps a sent write unknown and says do not resend.
    "GH_WRITE_UNKNOWN": (False, "ok"),
    "native:TOOL_ERROR:GH_WRITE_UNKNOWN": (True, "error"),
    # Q: the bare warning is legacy ok; the native error attests GitHub refused the write with no effect.
    "GH_WRITE_NOT_APPLIED": (False, "ok"),
    "native:TOOL_ERROR:GH_WRITE_NOT_APPLIED": (True, "error"),
    # Q: a failed precondition is an error in both forms; the native refusal attests no write was sent.
    "GH_EXPECTATION_FAILED": (True, "error"),
    "native:TOOL_ERROR:GH_EXPECTATION_FAILED": (True, "error"),
    # Q: the bare warning is legacy ok; the native argument refusal redirects the mutation to github_write.
    "GH_API_READ_ONLY": (False, "ok"),
    "native:TOOL_ARG_ERROR:GH_API_READ_ONLY": (True, "argument_error"),
    # Q: readback differs after a confirmed write; keep completed/ok with its warning so no retry duplicates the effect.
    "GH_WRITE_READBACK_MISMATCH": (False, "ok"),
    "native:OK:GH_WRITE_READBACK_MISMATCH": (False, "ok"),
    # #1657: only missing logs are unavailable; status/stop retain warnings.
    "SERVICE_NOT_FOUND": (False, "ok"),
    "native:LEGACY_UNAVAILABLE:SERVICE_NOT_FOUND": (True, "unavailable"),
    # services `_start_service` over an exited record: a restart refused because the previous start's processes are
    # not confirmed ended, or another call still holds the name, publishes native LEGACY_BLOCKED with
    # process_not_started (the retire may already have signalled processes, so no operation_outcome). The bare text
    # keeps the recorded identifier row's answer (delta A.1657); only the native pair is new to the harvest.
    "SERVICE_ALREADY_RUNNING": (True, "blocked"),
    "native:LEGACY_BLOCKED:SERVICE_ALREADY_RUNNING": (True, "blocked"),
    # ``skill_exec`` refusing a skill use lease publishes native LEGACY_BLOCKED. The bare text keeps the
    # recorded identifier row's answer; only the native pair is new to the harvest.
    "SKILL_EXEC_BLOCKED": (True, "blocked"),
    "native:LEGACY_BLOCKED:SKILL_EXEC_BLOCKED": (True, "blocked"),
    # #1657: containment failure is already an error through the legacy adapter
    # (LEGACY_TOOL_ERROR). Its new native TOOL_ERROR publication preserves that
    # outcome when wrapped by an authority-refusal message after a local commit.
    # Only the native producer is new; retain the historical text golden intact.
    "EVOLUTION_ORPHAN_CONTAINMENT_FAILED": (True, "error"),
    "native:TOOL_ERROR:EVOLUTION_ORPHAN_CONTAINMENT_FAILED": (True, "error"),
    # Body-candidate admission adds these two markers after the retired golden
    # source. Pin what the live classifier actually answers; do not backfill a
    # historical answer from a checkout that never emitted these strings.
    "CANDIDATE_ALREADY_BOUND": (False, "ok"),
    "IN_PLACE_REQUIRES_CYBER_PRO": (False, "ok"),
    "native:ACCESS_BLOCKED:CANDIDATE_ALREADY_BOUND": (True, "blocked"),
    "native:ACCESS_BLOCKED:IN_PLACE_REQUIRES_CYBER_PRO": (True, "blocked"),
    # Declared-source admission is a new native argument refusal. The retired
    # text adapter never recognized this marker; do not fabricate its golden.
    "INPUT_SOURCE_SELECTION_UNSUPPORTED": (False, "ok"),
    "native:TOOL_ARG_ERROR:INPUT_SOURCE_SELECTION_UNSUPPORTED": (True, "argument_error"),
    # New merge producers are absent from the historical oracle. The partial
    # f-string harvest is a legacy warning; the real tool carries TOOL_ERROR
    # (and argument refusals TOOL_ARG_ERROR) through its typed sidecar.
    "PR_MERGE_": (False, "ok"),
    "PR_MERGE_REFUSED": (False, "ok"),
    "native:TOOL_ERROR:PR_MERGE_": (True, "error"),
    "native:TOOL_ERROR:PR_MERGE_REFUSED": (True, "error"),
    "native:TOOL_ARG_ERROR:PR_MERGE_REFUSED": (True, "argument_error"),
    # PR detail markers: native errors vs bare-text legacy warnings; public writes carry the shared receipt.
    "PR_CREATE_UNKNOWN": (False, "ok"),
    "PR_EXISTS": (False, "ok"),
    "PR_PRECHECK_FAILED": (True, "error"),
    "PR_READY_UNKNOWN": (False, "ok"),
    "PR_UPDATE_UNKNOWN": (False, "ok"),
    "native:TOOL_ERROR:PR_CREATE_UNKNOWN": (True, "error"),
    "native:TOOL_ERROR:PR_EXISTS": (True, "error"),
    "native:TOOL_ERROR:PR_PRECHECK_FAILED": (True, "error"),
    "native:TOOL_ERROR:PR_READY_UNKNOWN": (True, "error"),
    "native:TOOL_ERROR:PR_UPDATE_UNKNOWN": (True, "error"),
    # Saved-setting selection uses the existing process access authority; its new
    # foreground refusal remains blocked through both text and native ACCESS_BLOCKED.
    "PROCESS_ENV_REFERENCE_BLOCKED": (True, "blocked"),
    # A command whose task deadline or execution budget is already spent starts no child
    # (shell_process.command_bound_spent): the substrate's refusal, after the golden source.
    "TASK_DEADLINE_BLOCKED": (True, "blocked"),
    # Stop now ending a running run_command/run_script publishes the calling tool's native SHELL_ERROR
    # (shell_process.unfinished_command_result). Only the native producer is new; the bare text keeps
    # its golden `ident:SHELL_ERROR` answer, restated here and retained intact.
    "SHELL_ERROR": (True, "shell_error"),
    "native:SHELL_ERROR:SHELL_ERROR": (True, "shell_error"),
    # A run_command/run_script that reaches its per-command timeout publishes the calling tool's native TOOL_TIMEOUT
    # (shell_process.unfinished_command_result). Only the native producer is new; the bare text keeps its golden
    # `ident:TOOL_TIMEOUT` answer, restated here and retained intact.
    "TOOL_TIMEOUT": (True, "timeout"),
    "native:TOOL_TIMEOUT:TOOL_TIMEOUT": (True, "timeout"),
    # Owner Batch4: a call the owner's Pause fenced before its launch handoff never
    # ran; it is the substrate's answer, homed with the other runtime refusals.
    "OWNER_PAUSE_NOT_STARTED": (True, "blocked"),
    # git_managed_postcommit: a managed merge whose post-commit gates Pause refused, and a
    # retained commit whose binding changed before Resume. Both publish typed results; the
    # bare texts carry no marker the adapter types, as for CANDIDATE_ALREADY_BOUND above.
    "OWNER_PAUSE": (False, "ok"),
    "native:LEGACY_BLOCKED:OWNER_PAUSE": (True, "blocked"),
    "MANAGED_UPDATE_POSTCOMMIT_CHANGED": (False, "ok"),
    "native:LEGACY_TOOL_ERROR:MANAGED_UPDATE_POSTCOMMIT_CHANGED": (True, "error"),
    "OWNER_LAUNCH_AUTHORITY_UNAVAILABLE": (True, "unavailable"),
    # Direction06 adds producer-owned whole-invocation phase, not a rewritten historical golden.
    "OWNER_OPERATION_REFUSED": (True, "blocked"),
    "TOOL_ADMISSION_UNAVAILABLE": (True, "unavailable"),
    "STOP_ACTION_CONFLICT": (True, "blocked"),
    "LIGHT_MODE_REPO_CHANGED": (False, "ok"),
    "BROWSER_ACTION_OUTCOME_UNKNOWN": (True, "error"),
    # #4450: a usable download could not be confirmed or retained. browse_page publishes TOOL_ERROR;
    # the bare marker also classifies as an error through the legacy _FAILED rule.
    "BROWSER_DOWNLOAD_FAILED": (True, "error"),
    # tools/vision.py `_no_image_route`: no configured model could take the image at all,
    # told apart from VLM_NO_VISION_MODEL (every candidate confirmed unable); same VLM family answer.
    "VLM_NO_MODEL": (True, "vlm_error"),
    # vlm_query keeps the reason an original was withheld before dispatch: size, unknown audio format,
    # no media route, or a recipient that changed after selection. All four publish VLM_ERROR.
    "VLM_MEDIA_TOO_LARGE": (True, "vlm_error"),
    "VLM_ERROR": (True, "vlm_error"),
    "VLM_NO_MEDIA_ROUTE": (True, "vlm_error"),
    "VLM_MEDIA_RECIPIENT_CHANGED": (True, "vlm_error"),
    # Foreign-install refusals (copied data folder, owner Q3): a parent escalation keeps its
    # approved plain delta and a forward names the foreign mailbox; both publish ACCESS_BLOCKED.
    "ESCALATE_UNWRITTEN": (True, "error"),
    "native:ACCESS_BLOCKED:ESCALATE_UNWRITTEN": (True, "blocked"),
    "TASK_FOREIGN_INSTALL": (False, "ok"),
    "native:ACCESS_BLOCKED:TASK_FOREIGN_INSTALL": (True, "blocked"),
    # imagegen.py adds its typed markers after the retired golden source.
    # Same contract shape as the VLM family: rate limit is a soft window
    # (text lane unaffected), unknown outcome and provider failure are errors.
    "IMAGE_RATE_LIMITED": (True, "unavailable"),
    "IMAGE_OUTCOME_UNKNOWN": (True, "error"),
    "IMAGE_NOT_DISPATCHED": (True, "unavailable"),
    "IMAGE_PROVIDER_REJECTED": (True, "error"),
    "IMAGE_RESULT_INCOMPLETE": (True, "error"),
    "PATH_BLOCKED": (True, "blocked"),
    # The actual skill-metadata target refusal publishes its specific native
    # code; standalone historical-style text retains the generic blocked code.
    "SKILL_PAYLOAD_BLOCKED": (True, "blocked"),
    "native:SKILL_PAYLOAD_BLOCKED:SKILL_PAYLOAD_BLOCKED": (True, "skill_payload_blocked"),
    # 03-PROJECTS: delegate_directory.integrate_directory_result cannot
    # acknowledge these requested apply/discard operations as completed.
    "INTEGRATE_DELEGATED_APPLY_UNCONFIRMED": (True, "integration_blocked"),
    "INTEGRATE_DELEGATED_DISCARD_UNCONFIRMED": (True, "integration_blocked"),
    # A confirmed engine refusal of a folder-copy apply: the files it wrote stay and the rest is
    # retained for a new explicit attempt; the requested apply did not complete.
    "INTEGRATE_DELEGATED_APPLY_REFUSED": (True, "integration_blocked"),
    # A folder-copy apply that would rest on the engine's delivery record of a refused apply while that record cannot
    # be read: nothing was sent.
    "INTEGRATE_DELEGATED_DELIVERY_UNREAD": (True, "integration_blocked"),
    # delegate_continuation.disposition_refusal: a captured result whose snapshot a
    # continuation took over, or may be taking over (a pending hand-over), is not
    # applied or rejected alone; nothing changes. Its peers' answer, asserted live.
    "INTEGRATE_DELEGATED_CONTINUATION_PENDING": (True, "integration_blocked"),
    "INTEGRATE_DELEGATED_SUPERSEDED": (True, "integration_blocked"),
    # An evidence-only investigation's capture is never integrated (#1609): its
    # refusal changes nothing and is its peers' answer, asserted live.
    "INTEGRATE_DELEGATED_INVESTIGATION_EVIDENCE": (True, "integration_blocked"),
    # #1969: an apply that had to prepare the capture returns it for inspection;
    # nothing is applied, recorded or released. The protocol worked, so the call is
    # no error, and its own bucket keeps it out of the success set (no effect).
    "INTEGRATE_DELEGATED_INSPECT_CAPTURE": (False, "inspection_required"),
    # #2070: named evidence that could not all be retained keeps its surviving copy;
    # apply and reject record nothing and change nothing, so it is its peers' answer.
    "INTEGRATE_DELEGATED_EVIDENCE_UNRETAINED": (True, "integration_blocked"),
    # A reject request cannot undo direct effects already in the folder.
    # The refusal belongs to this disposition, not to the earlier write.
    "INTEGRATE_DIRECTORY_ALREADY_APPLIED": (True, "integration_blocked"),
    "INTEGRATE_DIRECTORY_UNCONFIRMED": (True, "integration_blocked"),
    # An unsuccessful directory run published no file work product: nothing was
    # captured, so Apply applies nothing and keeps the engine copy; its peers' answer.
    "INTEGRATE_DELEGATED_NOTHING_CAPTURED": (True, "integration_blocked"),
    # subagent_integration refuses to accept mismatched or unavailable file
    # evidence, or to integrate direct folder results through another surface.
    "INTEGRATE_DIRECTORY_OUTPUT_MISMATCH": (True, "integration_blocked"),
    # A tree under the light per-task cap (a consciousness Act/Observe tree) may not land a
    # patch on the Ouroboros repository in any install mode (16.09): a new identifier.
    "INTEGRATE_CAPPED_TREE": (True, "integration_blocked"),
    "INTEGRATE_DIRECTORY_SURFACE_MISMATCH": (True, "integration_blocked"),
    "INTEGRATE_FILE_OUTPUTS_UNAVAILABLE": (True, "integration_blocked"),
    "INTEGRATE_APPLY_UNKNOWN": (True, "integration_blocked"),
    "INTEGRATE_COPY_BINDING_MISMATCH": (True, "integration_blocked"),
    # #2753 late native captures (subagent_integration.py `_locate_child_patch` / `_integrate_subagent_patch`,
    # subagent_integration_delegated.py `_integrate_git_capture`): a cancelled child, a capture that had to be
    # refreshed (or could not be), and an unreadable child result apply nothing to the target. Plain text the
    # registry adapts, so the live answer through the tool is the family's, the same as for the bare text.
    "INTEGRATE_NATIVE_CANCELLED": (True, "integration_blocked"),
    "INTEGRATE_CAPTURE_FAILED": (True, "integration_blocked"),
    "INTEGRATE_NATIVE_CAPTURE": (True, "integration_blocked"),
    "INTEGRATE_NATIVE_CAPTURE_UNAVAILABLE": (True, "integration_blocked"),
    "INTEGRATE_RESULT_UNREADABLE": (True, "integration_blocked"),
    # The delegated Git lane's own refusals: an unreceipted disposition
    # (INTEGRATE_DISPOSITION_UNWRITTEN) and an incomplete, unreversed staging
    # (INTEGRATE_APPLIED_UNSTAGED) are the INTEGRATE_ family's texts. The retired
    # pair recorded (True, integration_blocked) for both identifiers, and their
    # typed publications restore that exact answer instead of the generic provider
    # failure, so the bare text and the native pair are asserted live here.
    "INTEGRATE_DISPOSITION_UNWRITTEN": (True, "integration_blocked"),
    "INTEGRATE_APPLIED_UNSTAGED": (True, "integration_blocked"),
    "native:INTEGRATION_BLOCKED:INTEGRATE_DISPOSITION_UNWRITTEN": (True, "integration_blocked"),
    "native:INTEGRATION_BLOCKED:INTEGRATE_APPLIED_UNSTAGED": (True, "integration_blocked"),
    # The harvest puts every identifier first. A standalone capture failure
    # is an error; the actual successful-write suffix is pinned separately.
    "OUTPUT_CAPTURE_FAILED": (True, "error"),
    # The two promotion receipts gained the warning marker their identifier needs
    # to be read at all (14.09): before it, `PROMOTE_REJECTED: task … was not
    # scheduled` opened line 1 with no marker and every refused promotion was a
    # SUCCESSFUL tool call. New identifiers to the harvest, so their live answer is
    # asserted here instead of borrowing an old tree's answer for a text it never saw.
    "PROMOTE_REJECTED": (True, "tool_reported_failure"),
    "PROMOTE_UNCONFIRMED": (True, "tool_reported_failure"),
    # ensure_project_scope joined the receipt rail (15.09): its refused / unconfirmed
    # bind outcomes are new identifiers, registered beside the routing family and
    # asserted live here for the same reason as the promotion receipts above.
    "SCOPE_REJECTED": (True, "tool_reported_failure"),
    "SCOPE_UNCONFIRMED": (True, "tool_reported_failure"),
    "TOOL_ERROR": (True, "error"),
    "native:TOOL_REPORTED_FAILURE:TOOL_ERROR": (True, "tool_reported_failure"),
    # extension_dispatch's async runner that ended without a result is the first
    # EXTENSION_ERROR producer with a literal first line, so the harvest now sees
    # the pair. Its code answers as the shape:extension_handler_error row does (A.17).
    "native:EXTENSION_ERROR:TOOL_ERROR": (True, "extension_error"),
    # Release admission split its one PREFLIGHT_BLOCKED text in two: a source it
    # could not read is unavailable evidence, not a candidate defect. The new
    # identifier reaches its text through the `code` variable, so it is declared
    # in the corpus' interpolated list and answered live here — the retired pair
    # never saw a tree that emitted it.
    "PREFLIGHT_UNAVAILABLE": (True, "unavailable"),
    # Peer admission adds current producers; the historical fixture stays intact.
    "TASK_CANCEL_STATE_UNAVAILABLE": (True, "unavailable"),
    # #939: the new marker alone is a legacy warning. The actual scheduling
    # refusal publishes TOOL_ERROR with reason=task_lifetime_exhausted; pin both
    # answers without inventing a retired-golden entry or changing the producer.
    "TASK_LIFETIME_EXHAUSTED": (False, "ok"),
    "native:TOOL_ERROR:TASK_LIFETIME_EXHAUSTED": (True, "error"),
    # #1262: an enabled MCP server with no current listing makes a name's existence
    # unknown — the provider's unavailability, never the caller's unknown tool.
    "MCP_CATALOG_UNAVAILABLE": (True, "unavailable"),
    "TASK_FORBIDDEN": (True, "blocked"),
    "native:LEGACY_BLOCKED:TASK_FORBIDDEN": (True, "blocked"),
    # #1412: send_user_message(destination="main") refuses a caller with no Main
    # voice (delegated, Presence, agent-to-agent) through native ACCESS_BLOCKED.
    "MAIN_NOTICE_BLOCKED": (True, "blocked"),
    "native:ACCESS_BLOCKED:MAIN_NOTICE_BLOCKED": (True, "blocked"),
    # #1074: an admitted, absent path is a discovery miss — a successful call with
    # a warning, the list_files/read_file parity. search_code's miss is a new
    # identifier; the image loader now publishes the already-recorded
    # FILE_NOT_FOUND text natively as LEGACY_WARNING (the plain answer is unchanged).
    "SEARCH_NOT_FOUND": (False, "ok"),
    "FILE_NOT_FOUND": (False, "ok"),
    "native:LEGACY_WARNING:FILE_NOT_FOUND": (False, "ok"),
    # Skills v4 sources are new producers, absent from the retired oracle. Plain
    # *_ERROR markers are legacy errors; *_REFUSED markers are legacy warnings.
    # The live tools publish argument errors or host failures explicitly, including
    # bad-check arguments returned by the installer. Keep the old golden intact.
    "SKILL_INSTALL_ERROR": (True, "error"),
    "SKILL_INSTALL_REFUSED": (False, "ok"),
    "SKILL_SOURCES_ERROR": (True, "error"),
    "SKILL_SOURCES_REFUSED": (False, "ok"),
    "SKILL_UPDATE_ERROR": (True, "error"),
    "SKILL_UPDATE_REFUSED": (False, "ok"),
    "native:TOOL_ARG_ERROR:SKILL_INSTALL_ERROR": (True, "argument_error"),
    "native:TOOL_ARG_ERROR:SKILL_INSTALL_REFUSED": (True, "argument_error"),
    "native:TOOL_ARG_ERROR:SKILL_SOURCES_ERROR": (True, "argument_error"),
    "native:TOOL_ARG_ERROR:SKILL_UPDATE_ERROR": (True, "argument_error"),
    "native:TOOL_ARG_ERROR:SKILL_UPDATE_REFUSED": (True, "argument_error"),
    "native:TOOL_ERROR:SKILL_INSTALL_REFUSED": (True, "error"),
    "native:TOOL_ERROR:SKILL_SOURCES_ERROR": (True, "error"),
    "native:TOOL_ERROR:SKILL_SOURCES_REFUSED": (True, "error"),
    "native:TOOL_ERROR:SKILL_UPDATE_REFUSED": (True, "error"),
    # Owner decision (PR #1636): an exact edit that leaves .py/.json unparsable is
    # applied and reported, never refused; the warning is a successful call.
    "SYNTAX_WARNING": (False, "ok"),
    # control_runtime `_send_user_message`: a relay answer that cannot be recorded as owed sends nothing and
    # keeps the relay open, published as native CAPABILITY_UNAVAILABLE. The bare warning names no suffix the
    # retired text chain keyed on, so it is the generic ok the retired chain gave FOCUS_STALE and CHERRY_PICK_CONFLICT.
    "RELAY_RETURN_NOT_OWED": (False, "ok"),
    "native:CAPABILITY_UNAVAILABLE:RELAY_RETURN_NOT_OWED": (True, "unavailable"),
    # #3759 control_runtime `_relay_answered`: whether the relay already has its first answer cannot be read (the outbox
    # forgot it, history is inconclusive), so nothing is sent and the relay stays open: publish_no_effect with native
    # CAPABILITY_UNAVAILABLE, as RELAY_RETURN_NOT_OWED above. The bare `_UNKNOWN` warning is the retired chain's ok.
    "RELAY_RETURN_UNKNOWN": (False, "ok"),
    "native:CAPABILITY_UNAVAILABLE:RELAY_RETURN_UNKNOWN": (True, "unavailable"),
    # #4261 linked installations. On refusal tools/peer_letter.py `_ask_sender` records no new question or wait.
    # Outside a letter's root or when the place holds the words (PEER_WORDS_HELD leads the text), it publishes
    # ACCESS_BLOCKED. A terminal letter, a reserved answer or another open question gives OWNER_OPERATION_REFUSED.
    # So does a leading ASK_SENDER_NOT_SENT when another wait is already armed. That wait stays in place.
    # A letter's task cannot start separately billed work (peer_letters.separate_work_refusal, for start_task,
    # schedule_followup, deep review and evolution) or change another task's schedules (followup.py `_manage_schedules`).
    # Both publish native ACCESS_BLOCKED before any effect. The retired text classifier reads `_UNAVAILABLE`
    # as unavailable and the other bare markers as generic ok. Only the typed results carry these refusals.
    "ASK_SENDER_UNAVAILABLE": (True, "unavailable"),
    "native:ACCESS_BLOCKED:ASK_SENDER_UNAVAILABLE": (True, "blocked"),
    "PEER_WORDS_HELD": (False, "ok"),
    "native:ACCESS_BLOCKED:PEER_WORDS_HELD": (True, "blocked"),
    "ASK_SENDER_SETTLED": (False, "ok"),
    "native:OWNER_OPERATION_REFUSED:ASK_SENDER_SETTLED": (True, "blocked"),
    "ASK_SENDER_ANSWER_RESERVED": (False, "ok"),
    "native:OWNER_OPERATION_REFUSED:ASK_SENDER_ANSWER_RESERVED": (True, "blocked"),
    "ASK_SENDER_QUESTION_OPEN": (False, "ok"),
    "native:OWNER_OPERATION_REFUSED:ASK_SENDER_QUESTION_OPEN": (True, "blocked"),
    "ASK_SENDER_NOT_SENT": (False, "ok"),
    "native:OWNER_OPERATION_REFUSED:ASK_SENDER_NOT_SENT": (True, "blocked"),
    "LETTER_WORK_STARTS_NO_SEPARATE_WORK": (False, "ok"),
    "native:ACCESS_BLOCKED:LETTER_WORK_STARTS_NO_SEPARATE_WORK": (True, "blocked"),
    "LETTER_WORK_CHANGES_ONLY_ITS_SCHEDULES": (False, "ok"),
    "native:ACCESS_BLOCKED:LETTER_WORK_CHANGES_ONLY_ITS_SCHEDULES": (True, "blocked"),
    # #4213 control_routing `_start_refusal`: start_task(mine=true) while my human's consciousness switch is off (or a
    # Panic holds) stages and queues nothing: native RESOURCE_CONSTRAINT_BLOCKED, the bucket of the same tool family's
    # delegated-schedule refusal. The bare `_OFF` warning names no suffix the retired chain keyed on: generic ok.
    "OWN_TIME_OFF": (False, "ok"),
    "native:RESOURCE_CONSTRAINT_BLOCKED:OWN_TIME_OFF": (True, "resource_constraint_blocked"),
    # #2751 send family (owner_delivery.py `publish_delivery_receipt`, cards.py `_show_card`): a local-room frame an
    # inline turn has no consumer for, and a non-text frame for an unbound peer, queue nothing and publish native
    # CAPABILITY_UNAVAILABLE. The bare `_UNAVAILABLE` warning already reads unavailable; the bare `_UNSUPPORTED` one
    # names no suffix the retired chain keyed on, so it is the generic ok and only the typed result carries the refusal.
    "LOCAL_ROOM_UNAVAILABLE": (True, "unavailable"),
    "native:CAPABILITY_UNAVAILABLE:LOCAL_ROOM_UNAVAILABLE": (True, "unavailable"),
    "PEER_DELIVERY_UNSUPPORTED": (False, "ok"),
    "native:CAPABILITY_UNAVAILABLE:PEER_DELIVERY_UNSUPPORTED": (True, "unavailable"),
    # control_runtime `_fold_refusal`: a scratchpad fold that changed no block publishes native
    # TOOL_REPORTED_FAILURE for a failed fold and for a conflict alike. The bare `_FAILED` warning is the
    # retired chain's error (every prefix-free `_FAILED` golden row); a bare `_CONFLICT` reads as ok.
    "SCRATCHPAD_FOLD_FAILED": (True, "error"),
    "native:TOOL_REPORTED_FAILURE:SCRATCHPAD_FOLD_FAILED": (True, "tool_reported_failure"),
    "SCRATCHPAD_FOLD_CONFLICT": (False, "ok"),
    "native:TOOL_REPORTED_FAILURE:SCRATCHPAD_FOLD_CONFLICT": (True, "tool_reported_failure"),
    # control_runtime `_update_scratchpad`: the canonical blocks hold the change and only the markdown
    # projection is stale, so the warning trails a SUCCESSFUL write (status ok, code OK).
    "SCRATCHPAD_PROJECTION_STALE": (False, "ok"),
    # #3054 deployment policy: a repo mutation of the serving checkout or a write into an extension the
    # administrator requires is refused before any effect (registry_core.py publishes status blocked, code
    # MANAGED_BY_DEPLOYMENT; integrate_delegated_patch carries the same text in its string ABI). The code's own
    # spec (tool_result.py) is the protected bucket CORE_PROTECTION_BLOCKED already reads as, in both forms.
    "MANAGED_BY_DEPLOYMENT": (True, "protected_blocked"),
    "native:MANAGED_BY_DEPLOYMENT:MANAGED_BY_DEPLOYMENT": (True, "protected_blocked"),
    # #6067 an installed package refuses what would change its own program, before any Git and any effect. Four doors
    # publish the code: preflight_review in its string ABI, the registry's repository-mutation gate
    # (``serving_body_refusal``), a body candidate's typed refusal, and toggle_evolution, natively over Evolution's own
    # markerless sentence (``test_every_door_of_a_package_refuses_under_one_current_contract``). The bucket is the one
    # a deployment's refusal reads as.
    "PACKAGED_INSTALLATION": (True, "protected_blocked"),
    "native:PACKAGED_INSTALLATION:PACKAGED_INSTALLATION": (True, "protected_blocked"),
    # #3054 services `_stop_kept_service`: only a root task stops a service another task kept; refused before
    # any signal (native ACCESS_BLOCKED, completed_no_effect), the `_BLOCKED` family answer in both forms.
    "SERVICE_STOP_BLOCKED": (True, "blocked"),
    "native:ACCESS_BLOCKED:SERVICE_STOP_BLOCKED": (True, "blocked"),
    # The same stop's receipt refused (TOOL_ARG_ERROR) or naming no such service (LEGACY_UNAVAILABLE), both
    # completed_no_effect. The bare warnings name no suffix the retired chain keyed on, so they read the generic
    # ok its other `_REFUSED`/`_NOT_FOUND` rows gave (SERVICE_NOT_FOUND); only the typed result carries the refusal.
    "SERVICE_STOP_REFUSED": (False, "ok"),
    "native:TOOL_ARG_ERROR:SERVICE_STOP_REFUSED": (True, "argument_error"),
    "SERVICE_STOP_NOT_FOUND": (False, "ok"),
    "native:LEGACY_UNAVAILABLE:SERVICE_STOP_NOT_FOUND": (True, "unavailable"),
    # #3054 query_code over a work folder whose process the container did not confirm ended (WorkDomainUnsettled):
    # native TOOL_ERROR, backend_settled false; the first native publication, with its recorded text row's answer.
    "QUERY_CODE_ERROR": (True, "error"),
    "native:TOOL_ERROR:QUERY_CODE_ERROR": (True, "error"),
    # #3061 services `_stop_kept_service`: the kept service ended but its declared outputs are not all captured; the
    # first native publication of this identifier, with the same answer its recorded text row has.
    "ARTIFACT_OUTPUT_ERROR": (True, "artifact_output_error"),
    "native:ARTIFACT_OUTPUT_ERROR:ARTIFACT_OUTPUT_ERROR": (True, "artifact_output_error"),
    # #3032 review collection (#2779): the shared review-state lock refused a collection before it settled its wave;
    # nothing staged, the record kept, the same reference collects later. Both producers (review_change,
    # review_collection) publish native LEGACY_UNAVAILABLE; the bare `_BUSY` warning is the retired chain's ok.
    "REVIEW_STATE_BUSY": (False, "ok"),
    "native:LEGACY_UNAVAILABLE:REVIEW_STATE_BUSY": (True, "unavailable"),
    # join_ledger leaves the disposition unrecorded while child custody is held.
    # This plain warning uses the generic legacy bucket, not a typed success receipt.
    "CHILD_RESULT_DISPOSITION_BUSY": (False, "ok"),
    # Bare historical replies keep their answers; live write outcomes carry
    # typed availability and say whether this append's effect is unknown.
    "CHILD_RESULT_DISPOSITION_PARTIAL": (False, "ok"),
    "native:LEGACY_UNAVAILABLE:CHILD_RESULT_DISPOSITION_PARTIAL": (True, "unavailable"),
    "CHILD_RESULT_DISPOSITION_WRITE_FAILED": (True, "error"),
    "native:LEGACY_UNAVAILABLE:CHILD_RESULT_DISPOSITION_WRITE_FAILED": (True, "unavailable"),
    # #3687 loop_completion_schema.fixed_refusal: an older schedule's frozen ceiling fixes message/answer_sha256 on
    # presence_finish, refused before Safety/staging with native ACCESS_BLOCKED; bare `_ARGUMENT` is generic ok.
    "SCHEDULE_REPORT_FIXED_ARGUMENT": (False, "ok"),
    "native:ACCESS_BLOCKED:SCHEDULE_REPORT_FIXED_ARGUMENT": (True, "blocked"),
    # #3981 control_storage._read_refusal: a task outside what the caller may read is refused before anything is read
    # or proposed. The bare line is a policy denial like every ACCESS_BLOCKED publication; the retired pair never saw it.
    "ACCESS_BLOCKED": (True, "blocked"),
    # Settings files: the legacy text classifier uses the marker; native replies use the code.
    # A cleanup warning alone is an error. As a suffix it preserves the process's own result.
    "SECRET_FILES_INCOMPATIBLE": (False, "ok"),
    "native:TOOL_ARG_ERROR:SECRET_FILES_INCOMPATIBLE": (True, "argument_error"),
    "SECRET_FILES_UNAVAILABLE": (True, "unavailable"),
    "native:CAPABILITY_UNAVAILABLE:SECRET_FILES_UNAVAILABLE": (True, "unavailable"),
    "SECRET_FILES_INVALID": (False, "ok"),
    "native:TOOL_ARG_ERROR:SECRET_FILES_INVALID": (True, "argument_error"),
    "SECRET_FILES_PREPARATION_FAILED": (True, "error"),
    "native:TOOL_ERROR:SECRET_FILES_PREPARATION_FAILED": (True, "error"),
    "SECRET_FILE_CLEANUP_FAILED": (True, "error"),
}


def _live_answer(case) -> tuple[bool, str]:
    typed = typed_result(case)
    is_error = _typed_execution_failure(True, typed)
    return is_error, _typed_result_metadata(case.tool, case.text, is_error, typed)["status"]


def _published_answer(tool: str, result) -> tuple[bool, str]:
    is_error = _typed_execution_failure(True, result)
    return is_error, _typed_result_metadata(tool, result.text, is_error, result)["status"]


def test_current_producer_contracts_have_explicit_live_answers(subtests):
    """New producers need present contracts, never fabricated old answers."""
    for subject in tuple(CURRENT_PRODUCER_CONTRACTS):
        for detail in [": detail line\nbody line", " (fixture_tool): detail line\nbody line"]:
            with subtests.test(subject=subject, detail=detail):
                code = subject.split(":", 2)[1] if subject.startswith("native:") else ""
                identifier = subject.rsplit(":", 1)[-1]
                case = Case("current:" + subject, subject, "read_file", "⚠️ " + identifier + detail, code)
                assert _live_answer(case) == CURRENT_PRODUCER_CONTRACTS[subject]


@pytest.mark.parametrize(("failure", "tool"), [
    ("staged_hash", "skill_install"),
    ("landing", "skill_install"),
    ("bad_check", "skill_update"),
    ("empty_notes", "skill_update"),
])
def test_registry_failures_keep_the_current_producer_contract(registry_release, monkeypatch, tool, failure):  # noqa: F811
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.tools.registry import ToolContext
    from tests.test_skill_source_tools import _typed_call

    drive, storage, registry = registry_release
    registry["latest"] = "2.0.0"
    if tool == "skill_install":
        drive = drive.parent / "fresh-install"
    previous = read_install_record(drive, "demo")

    def fail(*args, **kwargs):
        raise OSError("injected registry disk failure")

    arguments = {"id": "clawhub/demo", "reason": "r"} if tool == "skill_install" else {
        "name": "demo", "mode": "replace"}
    bad_arguments = failure in {"bad_check", "empty_notes"}
    if bad_arguments:
        arguments.update(check="unknown" if failure == "bad_check" else "self", check_notes="")
    else:
        monkeypatch.setattr(storage, "_registry_install_record" if failure == "staged_hash"
                            else "_land_staged_into_data_plane", fail)
    result = _typed_call(tool, ToolContext(repo_dir=drive.parent, drive_root=drive), **arguments)
    expected_code = "TOOL_ARG_ERROR" if bad_arguments else "TOOL_ERROR"
    assert (result.status, result.code) == ("error", expected_code)
    if bad_arguments:
        assert '"code": "bad_check"' in result.text
    else:
        assert "injected registry disk failure" in result.text
    is_error = _typed_execution_failure(True, result)
    actual = (is_error, _typed_result_metadata(tool, result.text, is_error, result)["status"])
    assert actual == CURRENT_PRODUCER_CONTRACTS[f"native:{expected_code}:{tool.upper()}_REFUSED"]
    current = read_install_record(drive, "demo")
    assert (current or {}).get("release") == (previous or {}).get("release")


def test_spent_execution_budget_publishes_the_actual_scheduling_refusal(tmp_path, monkeypatch):
    from queue import Queue
    from ouroboros.tools import control_scheduling
    from ouroboros.tools.registry import ToolContext
    from tests.test_control_native_results import _published

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="bounded-parent")
    ctx.event_queue = Queue()
    monkeypatch.setattr(control_scheduling, "_inherited_execution_allowance", lambda _ctx: 0)
    monkeypatch.setattr(control_scheduling, "select_subagent_snapshot",
                        lambda *a, **kw: pytest.fail("spent allowance must refuse before child selection"))
    result = _published(ctx, "schedule_subagent", lambda: control_scheduling._schedule_task(
        ctx, subagent_id="unused", objective="Inspect", expected_output="Findings"),
        owner_delta="the exhausted execution allowance is a typed refusal")
    assert result.text == (
        "⚠️ TASK_LIFETIME_EXHAUSTED (schedule_subagent): this task's execution budget is spent; "
        "no child was scheduled. Finalize with what you have.")
    assert (result.status, result.code, dict(result.meta)) == (
        "error", "TOOL_ERROR", {"reason": "task_lifetime_exhausted"})
    is_error = _typed_execution_failure(True, result)
    assert (is_error, _typed_result_metadata("schedule_subagent", result.text, is_error, result)["status"]) == (
        CURRENT_PRODUCER_CONTRACTS["native:TOOL_ERROR:TASK_LIFETIME_EXHAUSTED"])
    from ouroboros import store

    assert ctx.event_queue.empty() and not store.store_path(tmp_path).exists()  # no child row was written


def test_unrecordable_relay_answer_publishes_the_current_producer_contract(tmp_path, monkeypatch):
    from queue import Queue
    from ouroboros.tools.control_runtime import _send_user_message
    from tests.test_control_native_results import _published
    from tests.test_owner_relay import context, source

    _row, handle = source(tmp_path)
    recipient = context(tmp_path)
    recipient.task_id, recipient.event_queue = "recipient", Queue()
    recipient._open_relays = {"once": {"relay_id": "once", "source": {"chat_id": 1, "address": handle, "label": "Main"}}}
    monkeypatch.setattr("supervisor.terminal_delivery.register_pending_delivery", lambda *_a, **_k: False)
    result = _published(recipient, "send_user_message", lambda: _send_user_message(
        recipient, "Response after relay", reply_to_relay="once"),
        owner_delta="an answer that cannot be recorded as owed is a typed unavailable refusal")
    assert (result.status, result.code) == ("unavailable", "CAPABILITY_UNAVAILABLE")
    assert "RELAY_RETURN_NOT_OWED" in result.text and recipient.event_queue.empty() and "once" in recipient._open_relays
    assert _published_answer("send_user_message", result) == (
        CURRENT_PRODUCER_CONTRACTS["native:CAPABILITY_UNAVAILABLE:RELAY_RETURN_NOT_OWED"])


@pytest.mark.parametrize(("identifier", "tool"), [
    ("LOCAL_ROOM_UNAVAILABLE", "send_user_message"),
    ("LOCAL_ROOM_UNAVAILABLE", "send_video"),
    ("LOCAL_ROOM_UNAVAILABLE", "send_links"),
    ("PEER_DELIVERY_UNSUPPORTED", "send_photo"),
    ("PEER_DELIVERY_UNSUPPORTED", "send_file"),
    ("PEER_DELIVERY_UNSUPPORTED", "show_card"),
])
def test_undelivered_send_frames_publish_the_current_producer_contract(tmp_path, monkeypatch, identifier, tool):
    """A send that queued nothing answers through the registry as the producer's typed refusal.

    LOCAL_ROOM_UNAVAILABLE: an inline Presence turn's local-room frame with no live queue, worker sink or
    supervisor bus (owner_delivery `_no_consumer`). PEER_DELIVERY_UNSUPPORTED: a non-text frame for an unbound
    peer, where text still goes. Real Place turns and their receipt words: tests/test_presence_send_receipts.py
    and tests/test_owner_live_delivery.py.
    """
    from queue import Queue
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from ouroboros.utils import WORKER_PROCESS_ENV

    def no_supervisor_bus(**_kwargs):
        raise RuntimeError("no supervisor event bus in this process")

    peer = identifier == "PEER_DELIVERY_UNSUPPORTED"
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    monkeypatch.delenv(WORKER_PROCESS_ENV, raising=False)
    monkeypatch.setattr("supervisor.workers.get_event_q", no_supervisor_bus)
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    (repo / "a.mp4").write_bytes(b"0" * 64)
    (repo / "a.txt").write_text("a report", encoding="utf-8")
    arguments = {"send_user_message": {"text": "A word."},
                 "send_photo": {"image_base64": base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 4096).decode()},
                 "send_video": {"file_path": str(repo / "a.mp4")}, "send_file": {"file_path": str(repo / "a.txt")},
                 "send_links": {"links": [{"label": "Docs", "url": "https://example.test/x"}]},
                 "show_card": {"title": "Status", "fallback_text": "All green",
                               "components": [{"type": "metric", "label": "Up", "value": "9"}]}}
    ctx = ToolContext(repo_dir=repo, drive_root=data, budget_drive_root=data, task_id="sender",
                      current_chat_id=-5 if peer else 1001, task_contract={},
                      task_metadata={} if peer else {"presence_event_identity": "place-event:fixture"})
    ctx.event_queue = Queue() if peer else None
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ctx)
    result = registry.execute_result(tool, arguments[tool])
    words = json.loads(result.text)["delivery"] if tool == "show_card" else result.text
    if peer and tool == "send_user_message":  # the refusal is the frame's, not the peer's: text is queued for it
        assert (result.code, words, len(ctx.pending_events)) == (
            "OK", "OK: message queued for delivery to the peer conversation.", 1)
        return
    assert words.startswith(f"⚠️ {identifier}: ") and "not delivered" in words, words
    assert (result.status, result.code) == ("unavailable", "CAPABILITY_UNAVAILABLE")
    assert not ctx.pending_events and (ctx.event_queue is None or ctx.event_queue.empty())
    assert _published_answer(tool, result) == CURRENT_PRODUCER_CONTRACTS[f"native:CAPABILITY_UNAVAILABLE:{identifier}"]


@pytest.mark.parametrize("scenario", ["fold_conflict", "fold_failed", "projection_stale"])
def test_scratchpad_warnings_publish_the_current_producer_contract(scratchpad_install, monkeypatch, scenario):  # noqa: F811
    from ouroboros.memory import Memory, ScratchpadFoldFailed
    from tests.test_scratchpad_fold import _tool

    identifier = f"SCRATCHPAD_{scenario.upper()}"
    _env, _memory, registry = scratchpad_install
    assert _tool(registry, content="a block for the fold to name").status == "ok"
    if scenario == "projection_stale":
        def stale_projection(self, blocks):
            raise OSError("injected projection failure")
        monkeypatch.setattr(Memory, "_write_scratchpad_markdown", stale_projection)
        result = _tool(registry, content="a block whose projection cannot be written")
        published, contract = ("ok", "OK"), CURRENT_PRODUCER_CONTRACTS[identifier]
    else:
        if scenario == "fold_failed":
            def refuse(self, *args, **kwargs):
                raise ScratchpadFoldFailed("write_failed", "injected disk failure")
            monkeypatch.setattr(Memory, "fold_scratchpad_blocks", refuse)
        result = _tool(registry, content="FOLD naming a block nobody holds.", replaces=["0" * 64])
        published = ("error", "TOOL_REPORTED_FAILURE")
        contract = CURRENT_PRODUCER_CONTRACTS[f"native:TOOL_REPORTED_FAILURE:{identifier}"]
    assert (result.status, result.code) == published and identifier in result.text
    assert _published_answer("update_scratchpad", result) == contract


@pytest.mark.parametrize("tool", ["write_file", "apply_patch", "edit_batch"])
def test_output_capture_warning_preserves_the_successful_write(tool):
    """workspace_file_outputs.capture_known_workspace_outputs runs post-write.

    Its failure suffix says the write remains applied. The native writer keeps
    its successful first line, and the caller must not retry the write itself.
    """
    warning = ("⚠️ OUTPUT_CAPTURE_FAILED: out.txt: OSError: artifact destination unavailable. "
               "The writes remain applied; do not repeat them to retry artifact capture.")
    text = (f"{tool}: changes are already on disk in the selected folder; "
            "no separate patch apply is needed.\n" + warning)
    case = Case("current:capture-suffix:" + tool, "OUTPUT_CAPTURE_FAILED", tool, text)
    assert _live_answer(case) == (False, "ok")
    assert _live_answer(case._replace(text=warning)) == CURRENT_PRODUCER_CONTRACTS["OUTPUT_CAPTURE_FAILED"]


@pytest.mark.parametrize("tool", ["edit_text", "apply_patch", "edit_batch"])
def test_syntax_warning_suffix_keeps_the_applied_edit_successful(tool):
    """edit_ops.edit_syntax_note trails an edit that already landed."""
    text = (f"✅ {tool} applied 1 edit(s) across 1 file(s):\n"
            "⚠️ SYNTAX_WARNING: content is not valid JSON in a.json; the edit WAS applied.")
    assert _live_answer(Case("current:syntax-suffix:" + tool, "SYNTAX_WARNING", tool, text)) == (False, "ok")


def test_an_unlisted_folder_keeps_the_successful_command_successful():
    """The text adapter sees the warning after the successful command's output."""
    from ouroboros.tools.process_facts import _format_process_output, describe_returncode
    from ouroboros.tools.shell_effects import UNLISTED_NOTE

    text = f"{describe_returncode(0)}\n{_format_process_output('all is written', '')}{UNLISTED_NOTE}"
    assert _live_answer(Case("current:unlisted-suffix", "CHANGED_FILES_UNKNOWN", "run_command", text)) == (False, "ok")


@pytest.mark.parametrize(("tool", "arguments", "marked"), [
    ("preflight_review", {"deterministic_only": True}, True),
    ("commit_reviewed", {"commit_message": "Say less"}, True),
    ("write_file", {"root": "system_repo", "path": "ouroboros/cli.py", "content": "x"}, True),
    ("toggle_evolution", {"enabled": True, "objective": "Say less"}, False),
])
def test_every_door_of_a_package_refuses_under_one_current_contract(package, monkeypatch, tool, arguments, marked):  # noqa: F811
    """The real producers, through the registry: a refusal its text cannot name keeps its cause in the code."""
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: (True, ""))
    registry, before = ToolRegistry(repo_dir=package.body, drive_root=package.data), package.tree()
    ctx = make_ctx(package.body, package.data, "root-doors")
    registry.set_context(ctx)
    result = registry.execute_result(tool, arguments)
    assert (result.status, result.code) == ("blocked", "PACKAGED_INSTALLATION"), result
    assert result.text.startswith("⚠️ PACKAGED_INSTALLATION: ") is marked and "source checkout" in result.text, result.text
    assert _published_answer(tool, result) == (
        CURRENT_PRODUCER_CONTRACTS["native:PACKAGED_INSTALLATION:PACKAGED_INSTALLATION"])
    assert not ctx.pending_events and package.tree() == before


def test_single_classifier_matches_the_retired_pair_except_approved_deltas(classification_corpus) -> None:
    golden = _golden()
    corpus = classification_corpus
    assert len(corpus) >= 600, "the corpus collapsed; a harvest regression would hide every delta"

    unexpected: list[tuple[str, dict, tuple[bool, str]]] = []
    unfired = set(APPROVED_DELTAS)
    for case in corpus:
        marker = _MARKER_RE.match(case.text.strip())
        identifier = marker.group(1) if marker else ""
        if case.key not in golden and identifier in CURRENT_PRODUCER_CONTRACTS:
            contract = CURRENT_PRODUCER_CONTRACTS.get(case.subject, CURRENT_PRODUCER_CONTRACTS[identifier])
            assert _live_answer(case) == contract, case.key
            continue
        assert case.key in golden, f"no golden answer for {case.key}: regenerate before trusting this run"
        old = golden[case.key]
        live = _live_answer(case)
        if live == (old["is_error"], old["status"]):
            continue
        delta = APPROVED_DELTAS.get(case.subject)
        expected = None if delta is None else (
            (delta.old_is_error, delta.old_status), (delta.new_is_error, delta.new_status)
        )
        if expected != ((old["is_error"], old["status"]), live):
            unexpected.append((case.key, old, live))
        else:
            unfired.discard(case.subject)

    assert not unexpected, f"unapproved classification changes: {unexpected[:12]}"
    assert not unfired, f"approved deltas that no longer fire (delete the rows): {sorted(unfired)}"


def test_every_approved_delta_names_an_owner_item() -> None:
    for subject, delta in APPROVED_DELTAS.items():
        assert delta.owner_item.startswith("A."), subject
        assert delta.reason.strip(), subject
        assert (delta.old_is_error, delta.old_status) != (delta.new_is_error, delta.new_status), subject


def test_native_golden_answers_have_identical_retired_text_inputs(classification_corpus) -> None:
    """The old pair ignores native codes; aliases must retain its exact input."""
    corpus = {case.key: case for case in classification_corpus}
    golden = _golden()
    for key, native in corpus.items():
        if not key.startswith("native:"):
            continue
        plain = corpus[f"ident:{key.split(':', 2)[2]}:plain"]
        assert (native.tool, native.text) == (plain.tool, plain.text)
        if key in golden:
            assert golden[key] == golden[plain.key]
        else:
            identifier = native.subject.split(":", 2)[-1]
            assert identifier in CURRENT_PRODUCER_CONTRACTS
            contract = CURRENT_PRODUCER_CONTRACTS.get(native.subject, CURRENT_PRODUCER_CONTRACTS[identifier])
            assert _live_answer(native) == contract
            assert _live_answer(plain) == CURRENT_PRODUCER_CONTRACTS[identifier]


def test_shape_golden_answers_match_their_own_identifier_line(classification_corpus) -> None:
    """A hand-added shape answer is derived from the golden, never invented.

    The retired pair is a pure text chain over the result's first marker line,
    so a producer shape opening with `⚠️ IDENT` records the answer the plain
    `ident:IDENT` case already holds, whatever tool published it and whatever
    detail follows. Every shape row captured from the golden's source tree obeys
    that, which is what lets a NEW shape row reuse the recorded identifier
    answer instead of guessing at a tree this repository no longer holds. It is
    the sibling of the native rule asserted above: same evidence, one axis over.

    A shape whose identifier the harvest cannot see has no row to compare and is
    skipped: the scratchpad upgrade keeps its marker and its name in two
    different literals, so no `ident:` case exists for it.
    """
    golden = _golden()
    checked = []
    for case in classification_corpus:
        if not case.key.startswith("shape:"):
            continue
        marker = _MARKER_RE.match(case.text.strip())
        if marker is None:
            continue
        plain = f"ident:{marker.group(1)}:plain"
        if plain not in golden:
            continue
        assert golden[case.key] == golden[plain], case.key
        checked.append(case.key)
    assert len(checked) >= 20, "the marker-led shape rows collapsed; the rule lost its witnesses"


def test_every_delta_without_a_producer_is_named_with_its_reason(producer_harvest) -> None:
    """The two unreachable deltas stay documented, never approved: an approved row
    that cannot fire would fail the table's own staleness direction."""
    assert set(_DELTAS_WITHOUT_A_PRODUCER).isdisjoint(APPROVED_DELTAS)
    for subject, reason in _DELTAS_WITHOUT_A_PRODUCER.items():
        assert reason.strip(), subject
    assert "SKILL_PAYLOAD_CONTROL_BLOCKED" not in producer_harvest.identifiers


def test_every_native_code_is_covered_by_the_corpus(classification_corpus, producer_harvest) -> None:
    """A producer cannot publish a code the differential has never classified.

    The text corpus is blind to a producer that assembles its text at runtime, and
    the (code, first line) harvest is blind for the same reason: it needs a literal.
    That blind spot let four extension terminals, both MCP unavailable terminals and
    the registry's unknown-tool publish change status with no test able to notice.
    Any new native code now fails here until a corpus case exercises it."""
    covered = {case.code for case in classification_corpus if case.code}
    uncovered = sorted(set(producer_harvest.native_codes) - covered)
    assert not uncovered, (
        "native producer codes no corpus case classifies (add a _PRODUCER_SHAPES "
        f"entry transcribed from the producer): {uncovered}"
    )


def test_a_self_reported_failure_is_telemetry_on_the_execution_axis() -> None:
    """Owner homing of `tool_reported_failure`, asserted where it is consumed.

    A provider that RAN and answered `{"ok": false}` is is_error=True — the counters
    and the anti-loop scan need that — but it must not degrade execution health,
    because `outcomes._LEDGER_NON_FAILURE_STATUSES` has declared the SAME status a
    non-failure since v6.83.0. Homing it as blocking-only made every unrecovered
    ext_/mcp_/read `{"ok": false}` land in `unresolved` on one axis while the ledger
    called it fine on the other. Asserted through the classifier, not by frozenset
    membership, so a future re-homing has to face the contradiction again."""
    from ouroboros._outcome_tool_errors import _classify_tool_errors

    buckets = _classify_tool_errors({"tool_calls": [{
        "tool": "ext_1_demo_screenshot",
        "status": "tool_reported_failure",
        "is_error": True,
        "result": '{"ok": false, "error": "HTTP 500"}',
    }]})
    assert [row["tool"] for row in buckets["policy_denials"]] == ["ext_1_demo_screenshot"]
    assert buckets["unresolved"] == []
    # And the two consumers agree: the ledger says the same about the same status.
    from ouroboros.outcomes import _LEDGER_NON_FAILURE_STATUSES

    assert "tool_reported_failure" in _LEDGER_NON_FAILURE_STATUSES
    # A recovered one is still credited: it is walked, not skipped.
    recovered = _classify_tool_errors({"tool_calls": [
        {"tool": "ext_1_demo_screenshot", "status": "tool_reported_failure",
         "is_error": True, "args": {"path": "/x/shot.png"}},
        {"tool": "ext_1_demo_screenshot", "status": "ok",
         "is_error": False, "args": {"path": "/x/shot.png"}},
    ]})
    assert len(recovered["recovered"]) == 1
    assert recovered["policy_denials"] == []


def test_a_control_refusal_typed_unavailable_is_the_substrates_answer() -> None:
    """Owner homing of `unavailable` (spec §1.15), asserted where it is consumed.

    A target the runtime cannot serve — a legacy control surface that is off, a
    task id this tree never registered — answers with the typed `unavailable`
    the A.21 producers ship (e.g. control_task_results' LEGACY_UNAVAILABLE). That
    is the SUBSTRATE saying no, not the agent failing: it stays is_error=True and
    blocking, but it must not land in `unresolved` and degrade execution health.
    `argument_error` deliberately stays degrading — a malformed call is the
    agent's own defect and feeds reflection. Asserted through the classifier, not
    by frozenset membership, so a re-homing has to face the split again."""
    from ouroboros._outcome_tool_errors import _classify_tool_errors

    buckets = _classify_tool_errors({"tool_calls": [{
        "tool": "get_task_result",
        "status": "unavailable",
        "is_error": True,
        "result": "⚠️ LEGACY_UNAVAILABLE: no result recorded for task_00000000",
    }]})
    assert [row["tool"] for row in buckets["policy_denials"]] == ["get_task_result"]
    assert buckets["unresolved"] == []
    # The other half of the §1.15 split: the agent's own malformed call degrades.
    mistake = _classify_tool_errors({"tool_calls": [{
        "tool": "get_task_result",
        "status": "argument_error",
        "is_error": True,
        "result": "⚠️ ROUTING_ARGUMENT: task_id is required",
    }]})
    assert mistake["policy_denials"] == []
    assert [row["tool"] for row in mistake["unresolved"]] == ["get_task_result"]


def test_golden_covers_every_harvested_producer(producer_harvest) -> None:
    """A producer added after the cutover has no golden answer, so it fails here
    instead of silently entering the tree with an unverified classification."""
    golden = _golden()
    missing = [
        identifier for identifier in producer_harvest.identifiers
        if f"ident:{identifier}:plain" not in golden and identifier not in CURRENT_PRODUCER_CONTRACTS
    ]
    assert not missing, f"new warning identifiers without a golden answer: {missing}"


def test_harvest_reads_changed_and_new_producers(tmp_path):
    """An explicit harvest is current even after the same root was read before."""
    source = tmp_path / "ouroboros" / "producer.py"
    source.parent.mkdir()
    source.write_text('ToolResult(code="BEFORE", text="⚠️ BEFORE: detail")\n', encoding="utf-8")
    before = harvest_producers(tmp_path)
    source.write_text('ToolResult(code="AFTER", text="⚠️ AFTER: detail")\n', encoding="utf-8")
    (source.parent / "new.py").write_text(
        'ToolResult(code="ADDED", text=message)\n', encoding="utf-8")
    after = harvest_producers(tmp_path)
    assert "BEFORE" in before.identifiers and "BEFORE" not in after.identifiers
    assert before.native_codes == ("BEFORE",)
    assert after.native_codes == ("ADDED", "AFTER")
    assert before.native_pairs == (("BEFORE", "BEFORE"),)
    assert after.native_pairs == (("AFTER", "AFTER"),)


def test_specific_identifiers_beat_their_family_and_families_beat_generic_markers() -> None:
    """Order, asserted as behaviour rather than as a position in a table."""
    def bucket(text: str) -> str:
        return TOOL_CODE_SPECS[LegacyTextResultAdapter.from_text("fixture_tool", text).code].outcome_bucket

    assert bucket("⚠️ SHELL_CWD_BLOCKED: escapes roots") == "cwd_blocked"
    assert bucket("⚠️ SHELL_EXIT_ERROR: exit_code=1") == "non_zero_exit"
    assert bucket("⚠️ SHELL_ENV_ERROR: bad env") == "shell_error"
    assert bucket("⚠️ RUN_SCRIPT_BLOCKED: interpreter") == "run_script_blocked"
    assert bucket("⚠️ RUN_SCRIPT_LAUNCH_ERROR: boom") == "run_script_error"
    assert bucket("⚠️ LIGHT_MODE_REPO_WRITE_BLOCKED: repo") == "light_mode_blocked"
    assert bucket("⚠️ INTEGRATE_TARGET_ERROR: not git") == "integration_blocked"
    assert bucket("⚠️ INTEGRATE_LOCK_TIMEOUT: busy") == "integration_blocked"
    assert bucket("⚠️ WRITE_FILE_ERROR: boom") == "write_file_blocked"
    assert bucket("⚠️ EDIT_TEXT_ERROR: old_str not found") == "edit_text_blocked"
    assert bucket("⚠️ APPLY_PATCH_ERROR: occurrence miscount") == "edit_ops_blocked"
    assert bucket("⚠️ EDIT_BATCH_ERROR: occurrence miscount") == "edit_ops_blocked"
    assert bucket("⚠️ DATA_WRITE_ERROR: refused") == "data_blocked"
    assert bucket("⚠️ SKILL_PAYLOAD_ARG_ERROR: bad selector") == "skill_payload_blocked"
    assert bucket("⚠️ ROOT_REQUIRED_USER_FILES: retry") == "root_required_user_files"
    assert bucket("⚠️ ROOT_REQUIRED_ACTIVE_WORKSPACE: retry") == "root_required_active_workspace"
    assert bucket("⚠️ RESOURCE_CONSTRAINT_BLOCKED: no network") == "resource_constraint_blocked"
    assert bucket("⚠️ RESOURCE_POLICY_BLOCKED: protected") == "resource_policy_blocked"
    assert bucket("⚠️ UNKNOWN_COARSE_BLOCKED: generic") == "blocked"
    assert bucket("⚠️ UNKNOWN_COARSE_ERROR: generic") == "error"
    # The one negation in the retired chain: an autocorrected command that also
    # exited non-zero must not read as a plain autocorrected success.
    assert bucket("⚠️ SHELL_REGEX_AUTO_CORRECTED: fixed\n⚠️ SHELL_EXIT_ERROR: exit_code=1") == "non_zero_exit"
    assert bucket("⚠️ SHELL_REGEX_AUTO_CORRECTED: fixed\nexit_code=0") == "ok_autocorrected"


def test_every_outcome_bucket_is_partitioned() -> None:
    """A new code cannot acquire a bucket the outcome classifier does not know.

    Without this, a call can be an honest error while `unresolved`, `policy_denials`,
    `recovered`, `cosmetic` and `ignored` are all empty — two numbers in one artifact
    contradicting each other, neither of them wrong."""
    known = (
        set(_BLOCKING_TOOL_STATUSES)
        | set(_POLICY_DENIAL_STATUSES)
        | set(_NON_BLOCKING_RECOVERABLE_STATUSES)
        | set(_NON_BLOCKING_READONLY_BLOCK_STATUSES)
        | set(_OK_TOOL_STATUSES)
        | set(_NON_EFFECT_OBSERVATION_STATUSES)
        | set(_UNPARTITIONED_BUCKETS)
    )
    unhomed = sorted({spec.outcome_bucket for spec in TOOL_CODE_SPECS.values()} - known)
    assert not unhomed, f"outcome buckets with no partition: {unhomed}"
    # Everything deliberately left out is named, and nothing else is.
    assert set(_UNPARTITIONED_BUCKETS) == {"vlm_error"}


# Text inspections that survive OUTSIDE the one classifier, with the reason each
# cannot be expressed as a tool-result code. The cap may shrink, never grow, and a
# module absent from this inventory may hold none at all: that is the executable
# form of "one adapter plus an inventory of residual string producers".
_RESIDUAL_TEXT_INSPECTIONS: Mapping[str, tuple[int, str]] = MappingProxyType({
    "ouroboros/outcomes.py": (5, "the FINAL ANSWER and service-teardown text, for which no ToolResult exists"),
    # ouroboros/reflection.py held six (all of them `_ERROR_MARKERS`) until owner
    # item I24 replaced that scan with the typed codes the trace already carries.
    # The row is gone rather than zeroed: a module absent from this inventory may
    # hold none at all, which is exactly the claim now.
    "ouroboros/memory.py": (1, "tools.jsonl rows appended by consciousness carry neither status nor code"),
    "ouroboros/tools/github.py": (12, "private helper-failure checks between two functions of one tool"),
    # Upstream re-homed the skill-publish helper checks into their own module
    # (skill_publish_github.py) — redistribution, not growth. The advisory
    # pipeline's seven (claude_advisory_review.py, preflight_review_run.py) and
    # the skill advisory critic's two (skill_review_prompt.py) left with that
    # pipeline; their rows are gone rather than zeroed.
    "ouroboros/skill_publish_github.py": (7, "private helper-failure checks between two functions of one tool"),
    # Post-cutoff upstream module: the request-wire custom-tool receipts compose
    # their own ⚠️ argument-error texts; predates the organ, upstream truth.
    "ouroboros/openai_chat_dispatch.py": (2, "private helper-failure checks between two functions of one tool"),
    "ouroboros/tools/core_file_tools.py": (1, "private helper-failure check between two functions of one tool"),
    # The two listing-side redaction markers moved with the restricted-subagent
    # read-denial policy (F2 absorption: core_file_tools -> core_secret_paths); the
    # inventory total is unchanged.
    "ouroboros/tools/core_secret_paths.py": (2, "listing-side redaction markers of the restricted-subagent read-denial policy"),
    "ouroboros/tools/services.py": (1, "private helper-failure check between two functions of one tool"),
    "ouroboros/tools/core.py": (1, "private helper-failure check between two functions of one tool"),
    "ouroboros/tools/control_delegation.py": (1, "private helper-failure check between two functions of one tool"),
})
_RESIDUAL_PATTERNS = ('startswith("⚠️', 'startswith(("⚠️', "_ERROR_MARKERS", "_INFRA_TEXT_PREFIXES")


def test_residual_text_inspection_inventory_does_not_grow() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    counted: dict[str, int] = {}
    for path in sorted((root / "ouroboros").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel == "ouroboros/tools/tool_result.py":
            continue  # the one classifier IS the inspection
        text = path.read_text(encoding="utf-8")
        hits = sum(text.count(pattern) for pattern in _RESIDUAL_PATTERNS)
        if hits:
            counted[rel] = hits

    new_modules = sorted(set(counted) - set(_RESIDUAL_TEXT_INSPECTIONS))
    assert not new_modules, f"a new module started classifying result text: {new_modules}"
    grew = {
        rel: (hits, _RESIDUAL_TEXT_INSPECTIONS[rel][0])
        for rel, hits in counted.items()
        if hits > _RESIDUAL_TEXT_INSPECTIONS[rel][0]
    }
    assert not grew, f"residual text inspections grew: {grew}"
    # The loop is the one that mattered: it holds none.
    assert "ouroboros/loop_tool_execution.py" not in counted


@pytest.mark.parametrize("case_key", ["shape:shell_no_match_autocorrected", "shape:shell_ok"])
def test_process_facts_stay_typed_not_parsed(case_key: str, classification_corpus) -> None:
    """The three post-rules that are NOT text classification keep working off meta."""
    case = next(item for item in classification_corpus if item.key == case_key)
    typed = typed_result(case)
    meta = _typed_result_metadata(case.tool, case.text, False, typed)

    assert meta["exit_code"] == dict(case.meta)["exit_code"]
    expected = "ok_autocorrected" if dict(case.meta).get("shell_regex_auto_corrected") else "ok"
    assert meta["status"] == expected
