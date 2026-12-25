"""Tool-call trace vocabulary and the execution-axis error classifier.

Extracted from ``outcomes.py`` (v6.90.x submarine unwind) so the typed-outcome
module stays under the hard module gate.  This module is a LEAF: it holds the
status/tool frozensets that partition a tool call into blocking / policy-denial /
cosmetic / ignored buckets, plus the classifier that walks a trace and applies
them.  It must never import ``ouroboros.outcomes`` — ``outcomes`` re-exports
every name here, so historical import sites
(``from ouroboros.outcomes import _classify_tool_errors, _POLICY_DENIAL_STATUSES``
in ``agent_task_pipeline`` and the tests) keep working unchanged.
"""

from __future__ import annotations

import json
import pathlib
import posixpath
from itertools import zip_longest
from typing import Any, Dict, List

SAFETY_HELD_STATUSES = frozenset({"safety_returned", "safety_unavailable"})  # a call Safety returned or could not read
WARN_SAFETY_OVERRIDDEN = "dangerous_safety_return_overridden"  # ``safety_overridden``: an objective warning
# The fact behind it, one name on the turn's trace and, monotonic, on the task's own document (``safety_records``).
SAFETY_OVERRIDE_FACT = "safety_dangerous_overridden"
HOST_INTERRUPTED = "interrupted"  # a control ended an issued call (``tool_call_log.host_settlement``): no tool failure
_BLOCKING_TOOL_STATUSES = frozenset({
    # T1: the statuses below the blank line were produced but partitioned nowhere,
    # so a call could be an honest error while every bucket of the honest breakdown
    # stayed empty. Each is homed by its nearest existing analogue (owner batch #4).
    "artifact_output_error",
    "artifact_output_undeclared",  # old records only: the note on a finished command is no error now
    "blocked",
    "cwd_blocked",
    "data_blocked",
    "edit_ops_blocked",
    "edit_text_blocked",
    "elevation_blocked",
    "error",
    "git_via_shell_blocked",
    "heal_mode_blocked",
    "integration_blocked",
    "light_mode_blocked",
    "non_zero_exit",
    "protected_blocked",
    "resource_constraint_blocked",
    "resource_policy_blocked",
    "run_script_blocked",
    "safety_violation",
    "shell_error",
    "skill_payload_blocked",
    "skill_state_blocked",
    "timeout",
    "unavailable",
    "user_files_path_blocked",
    "violation",
    "workspace_blocked",
    "write_file_blocked",
    "root_required_user_files",
    "root_required_active_workspace",

    "argument_error",            # nearest analogue: `error` (a malformed call)
    "executor_error",            # nearest analogue: `error` (the executor crashed)
    "extension_error",           # nearest analogue: `error` (the extension raised)
    "git_error",                 # nearest analogue: `error`; is_error stays false, so unreachable here
    "host_error",                # an actual host failure, not a control that cut a batch short
    "mcp_error",                 # nearest analogue: `error` (the provider reported one)
    "review_blocked",            # nearest analogue: `blocked`; is_error stays false, so unreachable here
    "run_script_error",          # nearest analogue: `error`
    # A tool that RAN and answered `{"ok": false}`: walked like a failure so the
    # recovery credit still applies, then routed to `policy_denials` below rather
    # than `unresolved`. It stays is_error=True for the counters and the anti-loop
    # scan, and it does NOT degrade the execution axis — which is what
    # `outcomes._LEDGER_NON_FAILURE_STATUSES` has declared about the SAME status
    # since v6.83.0 ("the tool ran and answered honestly; a finding, not a
    # failure"). Homing it as blocking-only made the two consumers contradict each
    # other on every unrecovered ext_/mcp_/read `{"ok": false}`.
    "tool_reported_failure",
    "unknown_tool",              # nearest analogue: `error` (the tool does not exist)

    # Retired CODES, surviving STATUS names: `root_required`, `resource_blocked`
    # and `safety_error` are no longer published by any code (the merged parents
    # split, and the safety separator count is gone), but a task result written
    # before this change still carries the string, and this classifier reads those
    # traces back. Names stay; nothing new can produce them.
    "resource_blocked",
    "root_required",
    "safety_error",
}) | SAFETY_HELD_STATUSES
# Buckets deliberately left OUT of every partition, each with its reason. The
# totality assertion in tests/test_tool_classification_differential.py fails if a
# new code acquires a bucket that appears in neither a partition nor this set, so
# an unclassified outcome can no longer arrive silently.
_UNPARTITIONED_BUCKETS = frozenset({
    # `vlm_error` (image too large / no vision model) is unpartitioned TODAY and
    # T1 preserves that: homing it would newly degrade execution health on two
    # image refusals that currently affect nothing, which no owner decision covers.
    "vlm_error",
})
_RECOVERY_TOOL_NAMES = frozenset({
    "edit_text", "apply_patch", "edit_batch",
    "run_command",
    "run_script",
    "start_service",
    "stop_service",
    "write_file",
})
# v6.57.0 — POLICY-denial statuses: the runtime/policy said "no" to an action
# (a `*_blocked` refusal, on ANY tool incl. writes/shell). This is telemetry, NOT
# an execution-health failure: the agent either found another way (its work is
# judged on the objective/review axis) or was honestly blocked. Distinct from the
# read-only `_NON_BLOCKING_READONLY_BLOCK_STATUSES` (which already demotes resource
# blocks on read-only tools) — this covers the WRITE/shell/integration blocks that
# previously forced execution=degraded + a false `tool_failure` headline even when
# the deliverable succeeded (the site-presentation incident: integration_blocked +
# LIST_FILES policy → degraded/tool_failure over a shipped site). A structural
# status partition (Bible P5 — never content matching). Genuine tool/exec failures
# (`error`, `*_error`, `non_zero_exit`, `shell_error`, `timeout`) and security-
# boundary hits (`violation`, an old record's `safety_violation`) are intentionally
# EXCLUDED and stay real failures. A call Safety returned or could not read
# (`safety_returned`, `safety_unavailable`) is no failure, nor is it
# telemetry: left standing, the open card names it (below). `unavailable` moved buckets in v7
# (owner decision, spec §1.15): see its entry below.
_POLICY_DENIAL_STATUSES = frozenset({
    # v6.90.x (submarine unwind): the confinement surfaces that leaked past the
    # partition as generic errors are typed — the user_files path block on READ
    # tools. The exit_code=0 undeclared-outputs note sat here while it was a refusal;
    # it is a non-error now, so only records written before that reach this walk
    # (the real artifact_output_error registration failure stays a genuine failure).
    "artifact_output_undeclared",
    "blocked",
    "cwd_blocked",
    "data_blocked",
    "edit_ops_blocked",
    "edit_text_blocked",
    "elevation_blocked",
    "git_via_shell_blocked",
    "heal_mode_blocked",
    "integration_blocked",
    "light_mode_blocked",
    "protected_blocked",
    "resource_constraint_blocked",
    "resource_policy_blocked",
    "run_script_blocked",
    "resource_blocked",
    "review_blocked",
    "skill_payload_blocked",
    "skill_state_blocked",
    # T1 (owner batch #4, operator homing): a provider that RAN and answered
    # `{"ok": false}` is honest telemetry on the execution axis, matching the
    # ledger's v6.83.0 declaration of the same status. It is NOT a runtime "no",
    # so it is named here by its EFFECT — recorded, never degrading — and the
    # bucket-level assertion in tests/test_tool_classification_differential.py
    # pins that effect rather than the membership.
    "tool_reported_failure",
    # v7 (owner §1.15): a target the runtime cannot serve — a control surface that
    # is off, a task id this tree never registered, a dead extension — is the
    # SUBSTRATE's answer, not the agent's mistake. It stays is_error=True and
    # blocking (the counters and anti-loop scan need it), but it must not degrade
    # execution health. `argument_error` deliberately stays OUT: a malformed call
    # is the agent's own defect.
    "unavailable",
    "user_files_path_blocked",
    "workspace_blocked",
    "write_file_blocked",
})
# T4 (v6.35.0): an unrecovered run_command/run_script non-zero exit / shell
# error — e.g. an X11-teardown `exit=1` after "138 passed", or an abandoned
# `find` probe on a nonexistent path — is cosmetic, not a degraded execution.
# NOTE: `non_zero_exit`/`shell_error` ARE in _BLOCKING_TOOL_STATUSES; this branch
# DELIBERATELY demotes them to a non-degrading "cosmetic" bucket (still recorded
# on the execution axis for monitoring) because the owner accepted that an
# ignored shell failure belongs on the LLM-review/objective axis, not the
# execution axis. TWO exclusions keep the demotion honest, symmetric in intent:
# `timeout` (never in the set — a stuck/aborted command is a real failure) and
# SIGNAL DEATH (D7, node-runtime sprint: a process killed by a signal —
# `_is_signal_death` below — is excluded at the branch, because a kernel
# CODESIGNING kill, an OOM kill, or an external `kill -9` is an
# execution-degrading fact, not an ignorable probe exit; the 43-SIGKILL macOS
# incident hid exactly here as "cosmetic"). Structural status/tool-name/typed-
# meta partition, never content matching (Bible P5).
_NON_BLOCKING_RECOVERABLE_STATUSES = frozenset({"non_zero_exit", "shell_error"})
_COSMETIC_TOOL_NAMES = frozenset({"run_command", "run_script"})


def _is_signal_death(item: Dict[str, Any]) -> bool:
    """TYPED signal-death test for one tool-call record (D7): the child died to
    a signal when the record's meta shows a NEGATIVE exit code or a signal name.

    Reads the typed ``exit_code``/``signal`` fields that the process-tool
    handler publishes structurally (loop_tool_execution merges them into
    result_meta); for LEGACY records the same keys were regex-harvested from
    the rendered text, so the read covers both generations. A record carrying
    NEITHER key cannot prove signal death and stays in the cosmetic bucket.

    POSIX semantics — declared residual, not faked portability: on Windows a
    killed process reports a large POSITIVE exit code (e.g. 0xC0000005) and no
    signal, so this partition cannot see a Windows kill; such a record remains
    cosmetic."""
    if str(item.get("signal") or "").strip():
        return True
    exit_code = item.get("exit_code")
    try:
        return exit_code is not None and int(exit_code) < 0
    except (TypeError, ValueError):
        return False
# A2: an UNRECOVERED access-policy block (resource_policy_blocked /
# resource_constraint_blocked) on a READ-ONLY exploratory tool — e.g. a
# read_file/search_code/query_code refused by the resource policy — is honest
# telemetry, not a degraded execution: the agent simply could not look there.
# DISTINCT from _NON_BLOCKING_RECOVERABLE_STATUSES / _COSMETIC_TOOL_NAMES so this
# never demotes a run_command resource block. Routed to a FULLY-IGNORED bucket (neither
# residual list) so it never reaches WARN_RESIDUAL_TOOL_ERRORS_WITHOUT_REVIEW — the goal is
# honest telemetry, not a new visible warning. The read-only tool whitelist reuses
# the capability SSOT (READ_ONLY_PARALLEL_TOOLS). Write/edit/data/protected/
# light_mode/integration blocks are intentionally NOT demoted here.
_NON_BLOCKING_READONLY_BLOCK_STATUSES = frozenset({"resource_policy_blocked", "resource_constraint_blocked"})


def _is_ignored_readonly_block(tool: str, status: str) -> bool:
    """A2 (v6.50.2) SSOT predicate: an access-policy block (resource_policy_blocked /
    resource_constraint_blocked) on a READ-ONLY exploratory tool is honest telemetry, not a
    degraded execution NOR a verification-ledger failure — the agent simply could not look
    there. Shared by ``_classify_tool_errors`` (execution axis) and ``build_verification_ledger``
    (has_failures) so both axes classify it identically. Non-read-only/effect tools (e.g. a
    run_command resource block) are NOT matched and stay real failures."""
    from ouroboros.tool_capabilities import READ_ONLY_PARALLEL_TOOLS

    return status in _NON_BLOCKING_READONLY_BLOCK_STATUSES and tool in READ_ONLY_PARALLEL_TOOLS

# Shared trace vocabulary.  ``_ROOT_WRITE_TOOLS`` / ``_OK_TOOL_STATUSES`` have TWO
# consumers — ``reviewable_effect_projection`` in ``outcomes`` and the
# root-required recovery branch in ``_classify_tool_errors`` below — so they live
# here, on the leaf, and ``outcomes`` imports them back rather than each side
# keeping its own copy.
_ROOT_WRITE_TOOLS = frozenset({"write_file", "edit_text", "apply_patch", "edit_batch"})  # patch/batch refuse scratch roots: any success is a reviewable effect
# `untyped` is the ok-status a dynamic provider body carries when nothing typed
# it; leaving it out would disqualify a successful extension call from crediting
# a recovery, which is not what "we could not type it" means.
# `artifact_output_undeclared` is a finished command carrying a note about files nobody declared:
# the command itself succeeded, so it credits a recovery and counts as an effect like any other
# (a record written while the note was a refusal carries `is_error` and never reaches these reads).
_OK_TOOL_STATUSES = frozenset({"", "ok", "ok_autocorrected", "untyped", "artifact_output_undeclared"})
# Typed observations, not failures or proof of a reviewable effect: a fresh capture
# before apply (#1969), or an accepted job whose clip is not yet available.
_NON_EFFECT_OBSERVATION_STATUSES = frozenset({"inspection_required", "video_generation_pending"})
_VIDEO_JOB_TOOLS = frozenset({"generate_video", "recover_video"})
_VIDEO_CREATE_NOT_SENT = frozenset({
    "TOOL_ARG_ERROR", "VIDEO_INPUT_INVALID", "VIDEO_ROUTE_UNAVAILABLE", "VIDEO_TASK_REQUIRED",
    "VIDEO_NOT_DISPATCHED", "VIDEO_POLICY_UNSUPPORTED",
})
_VIDEO_CREATE_REFUSALS = frozenset({"VIDEO_PROVIDER_REJECTED", "VIDEO_RATE_LIMITED"})


def _video_request_id(args: Any) -> str | None:
    """A recovery selects one order; a listing cursor never identifies a take."""
    if not isinstance(args, dict) or args.get("after_request_id"):
        return None
    request_id = args.get("request_id")
    if isinstance(request_id, str) and request_id and not any(c.isspace() for c in request_id):
        return request_id
    return None


def _video_attempt_id(call: Dict[str, Any]) -> str | None:
    meta = call.get("tool_result_meta")
    attempt = meta.get("video_attempt_id") if isinstance(meta, dict) else None
    return attempt if isinstance(attempt, str) and attempt else None


def _video_create_refusal_proven(call: Dict[str, Any]) -> bool:
    meta = call.get("tool_result_meta")
    return (call.get("tool_result_code") in _VIDEO_CREATE_REFUSALS and isinstance(meta, dict)
            and meta.get("video_create_rejected") is True)


def _video_wait_ended_invocation(call: Dict[str, Any]) -> str | None:
    if call.get("tool_result_code") != "TOOL_TIMEOUT":
        return None  # the same code from a handler has no outer wait-end evidence
    watch = call.get("late_watch")
    invocation = watch.get("invocation_id") if isinstance(watch, dict) else call.get("wait_ended_invocation_id")
    return invocation if isinstance(invocation, str) and invocation else None


def _video_recovered(item: Dict[str, Any], later: Dict[str, Any], pending_creates: set[str],
                     ended_create_waits: set[str], refusal_proven: bool) -> bool:
    """Credit the original take, or a corrected create when the first produced no order."""
    collected = later.get("tool_result_meta")
    if (later.get("tool") not in _VIDEO_JOB_TOOLS or not isinstance(collected, dict)
            or collected.get("artifact_registered") is not True):
        return False
    attempt = _video_attempt_id(later)
    if attempt is None:
        return False
    previous_attempt = _video_attempt_id(item)
    code, tool = item.get("tool_result_code"), item.get("tool")
    created = later["tool"] == "generate_video"
    origin = collected.get("video_origin_invocation_id")
    follows_ended_create = isinstance(origin, str) and origin in ended_create_waits
    if attempt != previous_attempt and (created or attempt in pending_creates or follows_ended_create):
        if tool == "generate_video" and code in _VIDEO_CREATE_NOT_SENT:
            return True
        if previous_attempt and (
                (tool == "recover_video" and code == "VIDEO_NOT_DISPATCHED")
                or (code in _VIDEO_CREATE_REFUSALS and refusal_proven)):
            return True
    if created:
        return False  # a new order cannot repair a paid or unknown original
    if previous_attempt:
        return attempt == previous_attempt
    invocation = _video_wait_ended_invocation(item)
    if invocation is None:
        return False
    if tool == "generate_video":
        return invocation == origin
    return _video_request_id(item.get("args")) == attempt


def _listed(value: Any) -> list | None:
    """A list argument as the call gave it: None where the log cut it, or where a refused call gave something else."""
    cut = not isinstance(value, list) or any(isinstance(item, dict) and "_truncated" in item for item in value)
    return None if cut else value


def _user_file_basenames(args: Dict[str, Any]) -> set[str]:
    """Lowercased file basenames declared in a write call's ``path`` and ``files[]``."""
    candidates = [args.get("path")]
    candidates.extend(entry.get("path") for entry in _listed(args.get("files")) or [] if isinstance(entry, dict))
    return {
        pathlib.PurePath(str(candidate or "")).name.lower()
        for candidate in candidates
        if str(candidate or "").strip()
    }


# What a built-in call acts on, by argument name; the second row only tells two such things apart. A call addressed under
# any other name has an address this record does not know, and unknown equals nothing.
_ADDRESS_ARGS = ("path", "file_path", "cmd", "script", "name", "outputs", "target", "number", "pr_number", "branch",
                 "sha", "shas", "task_id", "task_ids", "run_id", "place_id", "destination", "project_id", "topic", "skill",
                 "id", "service_id", "schedule_id", "source_id", "server", "key")
_PLACE_ARGS = ("root", "cwd", "repo", "bucket", "skill_name", "scope")
_CREATED_ARGS = ("title", "objective")  # a call that makes a new thing goes nowhere yet: it is known by what it makes
# What a retry may change and stay the same act: its words, its preconditions, its time. Whatever else differs at one
# address, a field only one of the two names included, may be the correction or another act done there, and nobody can
# tell which: no list of acts is kept.
_RETRY_WORDS = frozenset({"text", "body", "message", "note", "content", "caption", "summary", "description", "reason", "context"})
_RETRY_TERMS = frozenset({"expect", "expected_revision", "expected_head_sha", "timeout_sec"})


def _same_act(call: Dict[str, Any], later: Dict[str, Any]) -> bool:
    """Whether two calls of one tool to one address differ in nothing a retry may not change. What the log cut or
    masked may differ in the part it no longer shows, the fifty-first recipient for instance."""
    one, two = (row["args"] if isinstance(row.get("args"), dict) else {} for row in (call, later))
    return all(one.get(key) == two.get(key) and _whole(one.get(key)) is not None
               or key in _RETRY_WORDS and key in one and key in two for key in {*one, *two} - _RETRY_TERMS)


def _call_address(call: Dict[str, Any]) -> Dict[str, Any]:
    """What a call acts on, as its own record says it; empty when it does not. A skill's tool: the kind of act and all
    whom the declaration retained with this call says it reaches. An MCP tool, or a gateway naming its target inside, declares none."""
    from ouroboros.tool_effects import (
        bound_declaration, effect_of, retained_descriptor, target_values, touched_addresses, unread_targets)

    args, tool = call.get("args") if isinstance(call.get("args"), dict) else {}, str(call.get("tool") or "")
    if (descriptor := retained_descriptor(call)) is not None:
        effect = effect_of(tool, ext_tool=descriptor, args=args) if bound_declaration(descriptor) is not None else None
        if effect is None or effect.problem or unread_targets(effect, args):  # recipients the log cut are not known
            return {}
        targets, (touched, problem) = target_values(effect, args), touched_addresses(effect, args)
        reached = {"effect": effect.effect, "targets": targets, "touched": touched}
        return reached if (targets or touched) and not problem and "REDACTED" not in str(reached) else {}
    if tool.startswith(("ext_", "mcp_")) or tool in {"place_reply", "call_tool", "call_mcp_tool"}:
        return {}
    named = next((found for keys in (_ADDRESS_ARGS, _CREATED_ARGS)
                  if (found := {key: args[key] for key in keys if args.get(key) not in (None, "", [])})), {})
    address = {**named, **{key: args[key] for key in _PLACE_ARGS if args.get(key) not in (None, "")}} if named else {}
    return {} if any(isinstance(part, list) and _listed(part) is None for part in address.values()) else address


def _call_files(call: Dict[str, Any], *, copied: bool = False) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """``(named, written)``: the files one call names for its effect and those its own receipt says stand as it left
    them (``copied``: those whose copy also reached the result), each beside the root it was named under. An editor
    names them in ``files[]`` (then its ``path`` is not read), else in ``path``, ``edits[]`` or its patch; a command, in
    its declared outputs, which stand in its own folder. A list the log cut names nothing, and so does an argument of
    any other tool, whatever it is called."""
    from ouroboros.tool_access_types import _ALL_ROOTS
    from ouroboros.tools.edit_ops import patch_target_paths

    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    meta = call.get("tool_result_meta") if isinstance(call.get("tool_result_meta"), dict) else {}
    left: List[str] = []
    folder, tool = None, str(call.get("tool") or "")
    if tool not in {*_ROOT_WRITE_TOOLS, "run_command", "run_script"}:
        return set(), set()
    if tool in _ROOT_WRITE_TOOLS:
        root = meta.get("logical_root") or args.get("root") or "active_workspace"
        lists = [_listed(args[key]) for key in ("files", "edits") if args.get(key) is not None]
        paths = [] if None in lists else [
            None if args.get("files") else args.get("path"),
            *(row.get("path") for rows in lists for row in rows or () if isinstance(row, dict)),
            *patch_target_paths(str(args.get("patch") or ""))]
        left = [str(rel) for key in ("changed_paths", "unchanged_paths") for rel in meta.get(key) or ()]
        if left and meta.get("resolved_root"):  # however the other call spelled the file
            left += [f"{meta['resolved_root']}/{rel}" for rel in left]
        if copied:  # by the names it was called with: a bare one landed in a folder its receipt names
            left = [path for path in paths if isinstance(path, str) and _copy_made(path, meta)]
    else:
        folder = str(args.get("cwd") or "").replace("\\", "/").rstrip("/")
        root, _, inside = folder.partition("/")
        if root not in _ALL_ROOTS:
            root, inside = "active_workspace", folder
        paths = [posixpath.join(inside, path.strip().replace("\\", "/")) if isinstance(path, str) and path.strip() else ""
                 for path in _listed(args.get("outputs")) or []]
        left = [paths[at] for at in meta.get("outputs_saved") or () if at < len(paths)]
    where = "/".join(str(part) for part in (root, args.get("bucket"), args.get("skill_name")) if part)

    def key(path: str) -> tuple[str, str]:
        # The bare word starts a command in the deliverables folder, where an editor's bare name lands too; every other
        # spelling of ``user_files`` starts at home.
        name = posixpath.normpath(path.strip().replace("\\", "/"))
        shelf = root == "user_files" and ("/" not in name if folder is None else folder == root)
        return "user_files: deliverables" if shelf else where, name

    named, written = ({key(path) for path in listed if isinstance(path, str) and path.strip()} for listed in (paths, left))
    return named, written


def _copy_made(path: str, meta: Dict[str, Any]) -> bool:
    """Whether every row of the write's receipt that can be this file holds the digest of its copy in the result."""
    name = "/" + posixpath.normpath(path.strip().replace("\\", "/")).lstrip("/")
    copies = [copy for rel, copy in zip_longest(meta.get("changed_paths") or (), meta.get("changed_versions") or ())
              if name.endswith(f"/{rel}") or f"/{rel}".endswith(name)]
    return bool(copies) and all(copies)


def _landed_files(call: Dict[str, Any], named: set, written: set, *, registered: bool) -> set[tuple[str, str]]:
    """The files a later call left standing: an editor's, also the part that landed before it failed, and a command's
    declared outputs once registered, each by the command's own account where it kept one (``outputs_saved``).
    ``registered``: only what became a file of the result counts."""
    ok = not call.get("is_error") and str(call.get("status") or "ok") in _OK_TOOL_STATUSES
    if str(call.get("tool") or "") in _ROOT_WRITE_TOOLS and not registered:
        return named | written if ok else written
    if "outputs_saved" in (call.get("tool_result_meta") or {}):
        return written
    return named | written if ok and call.get("artifact_registered") else set()


def _whole(value: Any) -> str | None:
    """A recorded value as text, or None where the log cut or masked something in it: two such may have differed."""
    from ouroboros.artifacts import SANITIZER_OMISSION_MARKERS

    recorded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return None if any(marker in recorded for marker in (
        *SANITIZER_OMISSION_MARKERS, "***REDACTED", "*** REDACTED")) else recorded


def _whole_args(call: Dict[str, Any]) -> str | None:
    """The call's recorded arguments, whole."""
    return _whole(call["args"]) if isinstance(call.get("args"), dict) else None


def _held_call_identity(call: Dict[str, Any]) -> tuple[str, str] | None:
    """A retrospective match needs a positive address and the whole recorded call (an MCP call's empty argument object
    included: it is its whole call); it grants no retry."""
    from ouroboros.tool_effects import bound_declaration, effect_of, retained_descriptor, target_values, touched_addresses

    args, tool = call.get("args"), str(call.get("tool") or "")
    if not isinstance(args, dict) or not (args or tool.startswith("mcp_")) or (recorded := _whole_args(call)) is None:
        return None
    descriptor = retained_descriptor(call)
    if descriptor is not None:
        # Use only the declaration captured with this invocation, never the installed version at replay.
        if bound_declaration(descriptor) is None:
            return None
        effect = effect_of(tool, ext_tool=descriptor, args=args)
        touched, problem = touched_addresses(effect, args)
        values = target_values(effect, args)
        addressed = any(values.get(k) for k in (*effect.targets, effect.conversation)) or any(
            address.effect == effect.effect for address in touched)
        return (str(descriptor["extension_generation"]), recorded) if addressed and not (effect.problem or problem) else None
    if tool.startswith("mcp_"):  # Safety reads an MCP call as the exact call: its identical call is the same act
        return "", recorded
    if tool.startswith("ext_") or tool in {"place_reply", "call_tool", "call_mcp_tool"}:
        return None  # no historical declaration of the destination
    if tool in _VIDEO_JOB_TOOLS and "[REDACTED_PRIVATE_KEY]" in recorded:
        return None
    if tool == "generate_video":
        # Validate the same selector spelling as the producer, never resolve the current route at replay.
        from ouroboros.video_routes import _selector

        try:
            _selector(args.get("model"))
        except ValueError:
            return None
        return "", recorded
    if tool == "recover_video":
        return ("", recorded) if _video_request_id(args) else None
    # Enclosing root, cwd or repo alone never identifies an action. An integer GitHub target is an address too.
    targets = (args.get(key) for key in _ADDRESS_ARGS)
    if any(type(part) in (str, int) and str(part).strip() for target in targets
           for part in (target if isinstance(target, list) else [target])):
        return "", recorded
    return None


def _declared_read(call: Dict[str, Any]) -> bool:
    """A connector's own word that this tool only reads: a skill's declaration retained with the call, or the hint of
    an MCP server. Without one the host does not know."""
    from ouroboros.tool_effects import EFFECT_READ, bound_declaration, effect_of, retained_descriptor

    tool, descriptor = str(call.get("tool") or ""), retained_descriptor(call)
    return (tool.startswith("mcp_") or bound_declaration(descriptor) is not None) and effect_of(
        tool, ext_tool=descriptor, args=call.get("args")).effect == EFFECT_READ


def _tool_error_record(item: Dict[str, Any], *, recovered_by: int | None = None) -> Dict[str, Any]:
    record = {
        "tool": str(item.get("tool") or "unknown"),
        "status": str(item.get("status") or "error"),
        "exit_code": item.get("exit_code"),
        "signal": item.get("signal"),
        "result": str(item.get("result") or "")[:500],
    }
    # T11: forensic disclosure for the signal-death class - a millisecond
    # lifetime names a kernel kill, and the attested runtime separates a broken
    # PATH node from the bundled substitute. Absent keys stay absent.
    for extra in ("duration_ms", "resolved_runtime", "control_reason", "invocation_not_started"):
        if item.get(extra) is not None:
            record[extra] = item.get(extra)
    if recovered_by is not None:
        record["recovered_by_call_index"] = recovered_by
    from ouroboros.tool_capabilities import PURE_READ_TOOLS

    if record["tool"] in PURE_READ_TOOLS or _declared_read(item):
        record["read_only"] = True  # a known pure read: its failure stays in the details
    return record


# Owner 09.11 («Q1: A»): the badge means "look at this". Of the leftovers the record keeps, these are
# `details_only` and stay in the card's details: a call the tool refused for its arguments or because it named no
# tool (the mind saw the refusal at once; what it did next is its answer's to say), a command that ran and
# failed or timed out without being redone, which the host cannot tell from one the task went past, and a failed call
# that names no address (an MCP tool, a browser step) where the same tool then succeeded without naming one either: a
# corrected retry or another act, so it is not recovered and not a warning. Loud, as before: every other unrecovered error — an effect that did not land, an old record's send or command Safety
# stopped, a tool of unknown kind that ran and failed (MCP and extension tools included), a declared output that never
# registered — and a command killed by a signal
# (D7: a kernel, OOM or external kill is the install acting; the 43-SIGKILL incident once hid as "cosmetic"; only a
# directly spawned POSIX process reports one). A call Safety returned or could not read whose identical call
# (``_held_call_identity``) never got past Safety is no error: only the open Done card names it, never as a
# warning (owner 11.11, A).
_UNEXECUTED_STATUSES = frozenset({"argument_error", "unknown_tool"})
_DETAILS_ONLY_COMMAND_STATUSES = frozenset({"non_zero_exit", "shell_error", "timeout"})
# What the registry answers before its Safety check (``registry_core``: the guards, argument and target binding, mode
# and protection gates and the shell guard ahead of ``check_safety``; the MCP name lookup; an extension found not
# live; a launch refused at hand-off): such a call never got past Safety and leaves a held call named. A status a
# handler can return as well stays here, since naming a held call too long is the safe side.
_BEFORE_SAFETY_STATUSES = _UNEXECUTED_STATUSES | {HOST_INTERRUPTED} | frozenset({
    "blocked", "cognitive_tool_required", "cwd_blocked", "edit_ops_blocked", "edit_text_blocked", "error", "git_error",
    "git_via_shell_blocked", "light_mode_blocked", "protected_blocked", "resource_constraint_blocked", "resource_policy_blocked",
    "root_required_active_workspace", "root_required_user_files", "skill_payload_blocked", "unavailable",
    "user_files_path_blocked", "workspace_blocked", "write_file_blocked"})


def _is_details_only_leftover(record: Dict[str, Any]) -> bool:
    """The classifier's verdict, stamped on the record as ``details_only``: a call the tool refused before running,
    or a command that ran and failed or timed out (not killed by a signal). A known read is ``read_only`` instead."""
    if record.get("status") in _UNEXECUTED_STATUSES:
        return True
    return (record.get("tool") in _COSMETIC_TOOL_NAMES and record.get("status") in _DETAILS_ONLY_COMMAND_STATUSES
            and not _is_signal_death(record))


def warns_without_review(*bundles: Any) -> bool:
    """Owner 06.11 («A — изменения и команды») revised 09.11 («Q1: A»): with no review of the result, a leftover
    tool error turns Done into Done with warnings only when it is loud — neither a known pure read (``read_only``)
    nor a details-only leftover (``details_only``: a command that ran and failed or timed out, a call refused before
    running, one nobody can tell from the same tool's later success), nor a call Safety held. A record written before the flags existed stays loud; the twin of this
    predicate for the card's words is ``tool_error_words``."""
    return any(isinstance(error, dict) and not (error.get("read_only") or error.get("details_only")
                                                or error.get("status") in SAFETY_HELD_STATUSES)
               for errors in bundles for error in errors or [])


def safety_overridden(llm_trace: Dict[str, Any]) -> bool:
    """Whether the mind's own identical repeat let a call through over a DANGEROUS Safety reading in this turn: the
    durable trace fact recorded at release (``SAFETY_OVERRIDE_FACT``) or the typed host fact on its result
    (``tool_result`` meta ``safety_overridden``), never the note's words. Given a task's own document, its monotonic
    fact of the same name, which a terminal written without the turn's trace (a worker's death) still carries. My
    human's card releasing a call is no override, and a SUSPICIOUS release stays the mind's own call to make."""
    if llm_trace.get(SAFETY_OVERRIDE_FACT) is True:
        return True
    return any(isinstance(call, dict) and isinstance(call.get("tool_result_meta"), dict)
               and call["tool_result_meta"].get("safety_overridden") is True for call in llm_trace.get("tool_calls") or [])


def _classify_tool_errors(llm_trace: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    calls = [item for item in (llm_trace.get("tool_calls") or []) if isinstance(item, dict)]
    failed = any(item.get("is_error") for item in calls)  # a clean record compares nothing
    unresolved: List[Dict[str, Any]] = []
    recovered_items: List[Dict[str, Any]] = []
    cosmetic_items: List[Dict[str, Any]] = []
    ignored_items: List[Dict[str, Any]] = []
    policy_denials: List[Dict[str, Any]] = []
    files, addresses, wholes = ([read(call) for call in calls if failed] for read in (_call_files, _call_address, _whole_args))
    for idx, item in enumerate(calls):
        if item.get("status") == HOST_INTERRUPTED:
            ignored_items.append(_tool_error_record(item))  # neither a tool failure nor evidence of success
            continue
        if not item.get("is_error"):
            continue
        tool = str(item.get("tool") or "unknown")
        status = str(item.get("status") or "error")
        # COGNITIVE_TOOL_REQUIRED is an advisory redirect, not a task failure: the
        # agent is told to use update_identity/update_scratchpad/knowledge_write, but
        # a self-initiated cognitive write through the wrong tool must never fail the
        # task (that was the original "Привет fails" regression). Skip it entirely.
        if status == "cognitive_tool_required":
            # Kept for traces authored before the redirect stopped carrying an
            # error flag at its source; no live producer reaches this branch.
            continue
        # A2: an access-policy block on a READ-ONLY exploratory tool is honest
        # telemetry, not a degraded execution — fully ignored (recorded for
        # forensics) so it neither sets tool_failure nor raises a residual warning.
        if _is_ignored_readonly_block(tool, status):
            ignored_items.append(_tool_error_record(item))
            continue
        if status not in _BLOCKING_TOOL_STATUSES and tool not in _RECOVERY_TOOL_NAMES:
            continue
        # ROOT_REQUIRED_* redirects name a real misrouted deliverable. Each is
        # recovered ONLY when every blocked file name (path or files[]) is later
        # written via the root the redirect demanded (user_files ↔ active_workspace).
        # These branches are terminal: they never fall through to the generic
        # same-target/artifact_registered recovery, which could otherwise clear
        # them through a write to the wrong root (e.g. a run_command output).
        if status in ("root_required_user_files", "root_required_active_workspace"):
            required_root = (
                "user_files" if status == "root_required_user_files" else "active_workspace"
            )
            blocked_args = item.get("args") if isinstance(item.get("args"), dict) else {}
            blocked_names = _user_file_basenames(blocked_args)
            recovered_names: set[str] = set()
            for later in calls[idx + 1:]:
                if not (isinstance(later, dict) and not later.get("is_error")):
                    continue
                later_args = later.get("args") if isinstance(later.get("args"), dict) else {}
                later_root = str(later_args.get("root") or "")
                # active_workspace is these tools' DEFAULT root: a retry that simply
                # omits root already writes to the demanded place, so it earns the
                # recovery credit too (scope r2 — the explicit-arg-only match left a
                # real recovery marked unresolved → false execution-axis degradation).
                # user_files is never a default and still requires the explicit arg.
                root_matches = later_root == required_root or (
                    required_root == "active_workspace" and not later_root
                )
                if (
                    str(later.get("tool") or "") in _ROOT_WRITE_TOOLS
                    and root_matches
                    and str(later.get("status") or "ok") in _OK_TOOL_STATUSES
                ):
                    recovered_names |= _user_file_basenames(later_args)
            if not (blocked_names and blocked_names <= recovered_names):
                unresolved.append(_tool_error_record(item))
            else:
                recovered_items.append(_tool_error_record(item))
            continue
        recovered_by: int | None = None
        held = status in SAFETY_HELD_STATUSES
        held_identity = _held_call_identity(item) if held else None
        video_error = tool in _VIDEO_JOB_TOOLS and not held
        video_attempt = _video_attempt_id(item) if video_error else None
        refusal_proven = video_error and _video_create_refusal_proven(item)
        pending_creates: set[str] = set()
        ended_create_waits: set[str] = set()
        # What this call still owes: the files it named, less those its own receipt says landed; where an editor's files
        # landed and a registration failed, less those whose copy reached the result.
        registration = status in ("artifact_output_error", "artifact_output_undeclared")
        named, written = files[idx]
        if registration and tool in _ROOT_WRITE_TOOLS:
            written = _call_files(item, copied=True)[1]
        owed, address = named - written, addresses[idx]
        names_files, indistinct = bool(owed), False
        for later_idx, later in enumerate(calls[idx + 1:], start=idx + 2):
            later_tool = str(later.get("tool") or "")
            later_status = str(later.get("status") or "ok")
            if (video_error and later_tool == "generate_video" and later_status == "video_generation_pending"
                    and later.get("tool_result_code") == "VIDEO_GENERATION_PENDING" and not later.get("is_error")):
                # Pending proves only that this later create placed an order. Credit waits for its own clip.
                if (attempt := _video_attempt_id(later)) is not None:
                    pending_creates.add(attempt)
                continue
            if video_error and later.get("is_error"):
                # An error can carry evidence without itself delivering a clip.
                if later_tool == "recover_video" and video_attempt and _video_create_refusal_proven(later):
                    refusal_proven |= _video_attempt_id(later) == video_attempt
                if later_tool == "generate_video" and later_status == "timeout":
                    if (invocation := _video_wait_ended_invocation(later)) is not None:
                        ended_create_waits.add(invocation)
            if owed:
                owed = owed - _landed_files(later, *files[later_idx - 1], registered=registration)
                if not owed and not held and not video_error:  # by a call that itself failed on another file too
                    recovered_by = later_idx
                    break
            # The typed per-call fact that the mind's repeat let this call past Safety over a DANGEROUS reading
            # (``safety_overridden``) retires the hold whatever the tool then answered: a later failure or an unknown
            # delivery stays that call's own record. A SUSPICIOUS repeat carries no such fact.
            admitted = held and isinstance(later.get("tool_result_meta"), dict) and (
                later["tool_result_meta"].get("safety_overridden") is True)
            if not admitted and ((later_status in SAFETY_HELD_STATUSES | _BEFORE_SAFETY_STATUSES
                                  or later.get("invocation_not_started") is True) if held
                                 else later.get("is_error") or later_status not in _OK_TOOL_STATUSES):
                continue
            # The registry's cognitive redirect returns before the handler. Its trace bucket is now "ok"
            # (a hint, not a failure); only the published code distinguishes it here.
            if held and not admitted and later.get("tool_result_code") == "COGNITIVE_TOOL_REQUIRED":
                continue
            # A caller's wait ending does not show that its worker entered the handler. Use this call's
            # measured process facts instead: a process deadline or an exit code could not come from that wait.
            if held and not admitted and later_status == "timeout" and not (
                    later.get("timed_out") is True or type(later.get("exit_code")) is int):
                continue
            if video_error:
                # An empty path signature or a different take cannot clear a paid attempt's failure.
                recovered = _video_recovered(item, later, pending_creates, ended_create_waits, refusal_proven)
            elif held:
                recovered = later_tool == tool and held_identity is not None and held_identity == _held_call_identity(later)
            else:  # the same call again; the same act at the same address
                later_address = addresses[later_idx - 1]
                there = later_tool == tool and bool(address) and address == later_address
                recovered = (there and _same_act(item, later) or later_tool == tool and wholes[idx] is not None
                             and wholes[idx] == wholes[later_idx - 1] and address == later_address) and (
                                 not registration or not names_files and bool(later.get("artifact_registered")))
                indistinct = indistinct or later_tool == tool and not registration and (
                    there or not (names_files or address or later_address))
            if recovered:
                recovered_by = later_idx
                break
        if recovered_by is not None:
            recovered_items.append(_tool_error_record(item, recovered_by=recovered_by))
            continue
        if (
            status in _NON_BLOCKING_RECOVERABLE_STATUSES
            and tool in _COSMETIC_TOOL_NAMES
            and not _is_signal_death(item)
        ):
            # Unrecovered run_command/run_script non-zero exit: cosmetic, not
            # degrading. Signal death (negative exit_code / signal name in the
            # typed meta) falls THROUGH to the unresolved bucket — symmetric
            # with the timeout exclusion above (D7).
            cosmetic_items.append(_tool_error_record(item))
            continue
        if status in _POLICY_DENIAL_STATUSES:
            # v6.57.0 — an unrecovered POLICY refusal (the runtime said "no" to this
            # action) is telemetry, not an execution-health failure. Recorded for
            # forensics; does NOT set execution=degraded nor a `tool_failure` headline.
            policy_denials.append(_tool_error_record(item))
            continue
        unresolved.append(_tool_error_record(item))
        if indistinct and tool not in _ROOT_WRITE_TOOLS:
            unresolved[-1]["details_only"] = True  # a corrected retry or another act: the two calls do not say which
    for record in (*unresolved, *cosmetic_items):  # only the leftovers the badge reads carry the verdict
        if not record.get("read_only") and _is_details_only_leftover(record):
            record["details_only"] = True
    if len(unresolved) > 20:  # a result keeps the first twenty (``outcomes``): the ones its card names go first
        unresolved.sort(key=lambda record: not warns_without_review([record]))
    return {
        "unresolved": unresolved,
        "recovered": recovered_items,
        "cosmetic": cosmetic_items,
        "ignored": ignored_items,
        "policy_denials": policy_denials,
    }


def _unresolved_tool_errors(llm_trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    return _classify_tool_errors(llm_trace).get("unresolved") or []
