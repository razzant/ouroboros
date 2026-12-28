"""Scoped process configuration and facts at the handler→loop boundary.

R5 (node-runtime sprint, stream B): the process-tool handler measures its child
directly (returncode, POSIX signal name, wall-clock duration, and — via the
stream-A resolver attestation — the physically resolved runtime) and publishes
the facts through a THREAD-LOCAL slot; ``loop_tool_execution`` consumes them
for the same tool call and merges them into the typed ``result_meta``.

Thread-local, not ctx-scoped, because the tool executor runs each handler in
its own worker thread — the slot is therefore naturally per-in-flight-call,
and an ABANDONED (outer-timeout) handler thread that finishes late writes only
its own thread's slot and can never contaminate a later call's facts. Selected Settings values stay in the scoped launch environment; diagnostics
are redacted before publication. Runtime provenance is also rendered in the
result. A record with no typed
publication carries no process facts at all — under the typed-result organ
(D02) prose is never harvested into typed fields.

This lives outside ``tools/shell.py`` deliberately: it is a loop↔handler seam
(``tools/verify.py`` consumes the attested runtime through it too; run_script reads the
loop's persisted dispatch-source ref through it). It also holds ``check_output_views``, the masked
bounded views and durable whole-output source of a ``verify_and_record`` check. Keeping it here keeps
``shell.py`` under the repository's 1600-line hard size gate.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import pathlib
import re
import shutil
import stat
import sys
import threading
import time
from typing import Dict

from ouroboros.platform_layer import posix_signal_name


def settings_environment_allowed(ctx) -> bool:
    """Who may select Settings references, env or file: a top-level principal or operator control, and an acting
    subagent under this TASK's unrestricted mode (its own ``runtime_mode_cap`` included); never a Presence ceiling."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.consciousness_authority import effective_runtime_mode
    from ouroboros.presence_authority import presence_ceiling_from_context
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    from ouroboros.tool_access import active_tool_profile, _TOP_LEVEL_PRINCIPAL_PROFILES

    if presence_ceiling_from_context(ctx) is not None:
        return False
    profile = active_tool_profile(ctx)
    if profile == "acting_subagent":
        return mode_has_unrestricted_agency(
            effective_runtime_mode(get_runtime_mode(), getattr(ctx, "task_metadata", None)))
    return profile in (_TOP_LEVEL_PRINCIPAL_PROFILES | {"operator_control"})


def redact_process_data(value, *, stream=False):
    """Mask selected values and whole private-key blocks at result/receipt egress, retaining typed host facts.

    ``stream=True`` only for one process stream as written (``_format_process_output``): a key it cuts off is masked
    too. A result, receipt or note joins streams already masked one at a time; read again as one text, a BEGIN line one
    stream ends on could take the next stream's lines for a key."""
    from ouroboros.secret_masking import redact_known_values, redact_pem_private_keys, selected_value_walk

    secrets = selected_process_secrets()
    if isinstance(value, dict):
        # Host vocabulary/identity is not a child echo. In particular a one-char
        # selected secret must not rewrite PASS/status or receipt identity hashes.
        typed = {"tool", "status", "code", "contract_kind", "expected_match", "ts", "receipt_ts",
                 "criterion_source", "check_rendering", "root", "source", "kind",
                 "sha256", "content_sha256", "input_sha256", "output_sha256",
                 # The retained-output omission codes are host-owned controlled vocabulary and
                 # round-trip unchanged in the durable row and the typed result alike: a selected
                 # value equal to one must not rewrite the code (arbitrary text elsewhere masks).
                 "output_source_unavailable", "output_source_call_unavailable"}
        if value.get("operation_outcome") == "unknown":
            typed.add("operation_outcome")  # an executor's unknown completion is not process output
        if value.get("check_surface") == "unavailable":
            typed.add("check_surface")  # no artifact lifecycle observation was made
        if "comparison_cause" in value:
            from ouroboros._outcome_receipts import receipt_comparison_cause

            if receipt_comparison_cause(value):
                typed.add("comparison_cause")
        return {key: item if key in typed else redact_process_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_process_data(item) for item in value]
    if isinstance(value, str) and "-----BEGIN " in value:
        walk = selected_value_walk(value, secrets)
        masked = redact_pem_private_keys(value, walk=walk, unterminated=stream)
        return walk.finish(masked) if walk is not None else masked
    return redact_known_values(value, secrets)


def masked_process_text(raw, *, stream=True):
    """``raw`` masked once for every durable or shown copy of a process's text.

    The established diagnostic redaction (conventional token shapes, URL credentials, credential keys) reads the
    ORIGINAL text while the selected Settings values' occurrences are kept in view, so a range the first policy masks
    cannot leave the remainder of a selected value behind. With no selected occurrence the established single-source
    call runs, byte for byte. The WHOLE composition is one strict seam — walk construction, the conventional walk and
    the final rendering included: any masking failure raises ``MaskingFailed`` and the caller withholds the output
    (``output_source_unavailable: masking_failed``) instead of showing or storing a lossy mask; host-only typed facts
    pass ``redact_process_data`` untouched. ``raw`` may be a ``(stdout, stderr)`` pair: each stream is masked on its own
    and the two are joined as ``stdout + "\\n" + stderr`` (stderr only when the process wrote some), so a key one stream
    cuts off can neither hide the other stream's lines nor be closed by an END line the other one prints.
    ``stream=False`` for a note composed of text already masked (a byte comparison's): its private keys are read as
    whole blocks only, as ``redact_process_data`` reads every copy that joins streams."""
    from ouroboros.secret_masking import MaskingFailed, redact_pem_private_keys, selected_value_walk
    from ouroboros.utils import sanitize_tool_result_for_log

    if isinstance(raw, tuple):
        stdout, stderr = raw
        shown = masked_process_text(stdout, stream=stream)
        return shown + ("\n" + masked_process_text(stderr, stream=stream) if stderr else "")
    text = str(raw or "")
    try:
        secrets = selected_process_secrets()
        walk = selected_value_walk(text, secrets)
        text = redact_pem_private_keys(text, walk=walk, unterminated=stream)  # a cut-off key too
        if walk is None:
            return redact_process_data(sanitize_tool_result_for_log(text, strict=True))
        return walk.finish(sanitize_tool_result_for_log(text, walk=walk, strict=True))
    except MaskingFailed:
        raise
    except Exception as exc:  # noqa: BLE001 - fail closed: no partial text, no other leak of the failure
        raise MaskingFailed(f"the composed mask could not complete ({type(exc).__name__})") from exc


WITHHELD_PROCESS_OUTPUT = ("The process text is withheld: its mask could not complete (masking_failed). This note "
                           "carries no text; the check's own exit status, verdict and receipt are unaffected.")

WITHHELD_CHECK_OUTPUT = ("The process text is withheld: its mask could not complete (masking_failed); no output "
                         "source was retained and no reader is offered.")


def masked_process_or_withheld(raw, *, stream=True):
    """``masked_process_text(raw)`` for a diagnostic note, or the withheld note when the mask cannot complete.

    A note may lose its text that way; the caller's own verdict, exit status and receipt are not affected, and this
    helper is the diagnostic note's alone — the retained check source is a different fact and is not claimed here."""
    from ouroboros.secret_masking import MaskingFailed

    try:
        return masked_process_text(raw, stream=stream)
    except MaskingFailed:
        return WITHHELD_PROCESS_OUTPUT


_RAW_JSON_LINE_BREAKS = str.maketrans(dict.fromkeys("\x85\u2028\u2029", "\n"))


def receipt_line_safe(text):
    """``text`` with the line breaks ``str.splitlines`` honours but JSON writes raw (U+0085, U+2028, U+2029) folded to
    ``\\n``: a bounded preview stored in a receipt shows them as ordinary newlines (its row ends at LF alone)."""
    return str(text or "").translate(_RAW_JSON_LINE_BREAKS)


def _head_tail_view(text: str, cap: int) -> str:
    """Keep both head and tail (cap // 2 each) when text exceeds cap so failure summaries stay visible."""
    if len(text) <= cap:
        return text
    head = cap // 2
    tail = cap - head
    return f"{text[:head]}\n…[truncated {len(text) - cap} of {len(text)} chars]\n{text[len(text) - tail:]}"


def check_output_views(ctx, raw, *, captured=False, view_cap=4000, summary_cap=20000):
    """``(summary, reply_view, disclosure)`` of a check's PROCESS output: its ``(stdout, stderr)`` pair (or one text), each stream
    masked on its own (``masked_process_text``) and shown as stdout, then ``"\\n" + stderr``.

    Durable receipt evidence is bounded (``summary_cap``) and the reply is bounded separately for transport
    (``view_cap``); the cut is always disclosed, never silent (BIBLE P1). The joined form is checked for complete
    credential shapes before it feeds either view or the retained copy; the caller's matcher keeps the raw
    text. Views are built from the text ``read_file`` pages (CRLF folded): whole and trimmed when it fits the reply,
    else cut at the real beginning with the whitespace it has. When that body is longer than the reply view, the same
    masked text is retained whole as a ``tool_results`` source of this task in the canonical store
    (``persist_exact_text_source``: verified read-back, no rerun). The reply names the ``read_file`` call for the end,
    by line because ``start_char`` counts inside a line window, and states the retained body's own size and lines;
    the disclosure holds a compact ``output_source`` ref. Only that call (the address) is checked against selected
    values: one they would alter is not offered and nothing is stored for it; prose is masked by the registry wrapper
    as any reply. The call is then consulted once against this task's dispatch (``_offered_read``): offered with its
    Presence-bound arguments and the line its window starts on only if that window delivers the end; one it would
    refuse, retarget or bind short of the end keeps the source and its ref, and the reply says why instead of offering
    it (``output_source_call_unavailable``); the offered arguments are checked against selected values as well. Any other gap is said (``output_source_unavailable``), never an address.
    The summary folds the line breaks JSON writes raw (``receipt_line_safe``); the source keeps them. Notes about
    anything but the process (a byte comparison) are the caller's, beside these views.

    ``captured``: the check never returned (Stop now, timeout). What the host holds is "Captured masked output"; an
    observed exit proves nothing about the rest of what the process wrote, and none held is said so. ``raw=None``:
    the wait returned no stream at all, so whether the check wrote anything is unknown, and said so."""
    from ouroboros.tool_result_delivery import reader_text

    if captured and raw is None:
        return (unknown := "The interrupted wait returned none of the check's output; whether it wrote any is unknown."), unknown, {}
    from ouroboros.secret_masking import MaskingFailed

    try:
        masked = masked_process_text(raw)
        if isinstance(raw, tuple) and raw[1] and (
            selected_process_secrets() or ("-----BEGIN " in masked and "-----END " in masked)
        ):
            # A complete credential shape can appear at the join. Redact it here (with its omission marker), not
            # independently at each later egress. Never infer a cut-off key across the stream boundary.
            safe = masked_process_text(masked, stream=False)
            normalized = receipt_line_safe(reader_text(safe))
            if normalized != safe and (checked := masked_process_text(normalized, stream=False)) != normalized:
                safe = checked  # keep original separators unless the newline projection needs another mask
            if safe != masked:
                note = "[Part of the combined output was masked because it resembles credential material.]"
                masked = masked_process_text(note + "\n" + safe, stream=False)
    except MaskingFailed:
        return WITHHELD_CHECK_OUTPUT, WITHHELD_CHECK_OUTPUT, {"output_source_unavailable": "masking_failed"}
    if captured and not masked:
        return (none := "No captured output is available."), none, {}
    body = reader_text(masked)  # what read_file pages: the views, the stated size, lines and tail all come from this one text
    text = body.strip() if len(body) <= view_cap else body
    summary, reply = (_head_tail_view(text, cap) for cap in (summary_cap, view_cap))
    label = "Captured" if captured else "Full"
    if captured:
        summary, reply = (f"Captured masked output:\n{part}" for part in (summary, reply))
    summary = receipt_line_safe(summary)
    if len(body) <= view_cap:
        return summary, reply, {}
    from ouroboros.artifacts import actor_source_reference, persist_exact_text_source, task_artifact_dir_path, task_id_for_artifacts
    from ouroboros.tool_access import canonical_data_root

    gone = (f"No verified address for the {label.lower()} output ({len(body)} chars): this view is cut at {view_cap}, "
            f"the receipt summary keeps up to {summary_cap}.")
    try:
        task_id, source_id = task_id_for_artifacts(ctx), "verify_and_record-output"
        planned = actor_source_reference(category="tool_results", source_id=source_id, data=masked.encode("utf-8"), extension="txt")
        # read_file counts start_char inside its max_lines window, so the tail is addressed by its own line; it points
        # at the real end (trailing whitespace excluded), never before the start.
        rows, begin = body.splitlines(keepends=True), 0
        end = len(body.rstrip()) or len(body)  # the real end: trailing whitespace is not this run's content
        tail = max(0, end - view_cap)
        first = next((n for n, row in enumerate(rows) if (begin := begin + len(row)) > tail), len(rows) - 1)
        reader = {"root": "artifact_store", "path": planned["path"], "start_line": first + 1, "max_lines": len(rows) - first,
                  "start_char": tail - (begin - len(rows[first])), "max_chars": view_cap}
        if redact_process_data(_read_call(reader)) != _read_call(reader):  # the address itself must survive the wrapper's masking
            return summary, reply + "\n" + gone, {"output_source_unavailable": "address_masked"}
        # Canonical store, as the other retained tool sources: custody never promotes a fork's own ``source_handles``,
        # and ``read_file(root='artifact_store')`` reaches this one through ``retained_actor_source_read_target``.
        _, ref, issue = persist_exact_text_source(canonical_data_root(ctx), task_id, source_id=source_id, text=masked)
        if issue or ref.get("path") != planned["path"]:
            return summary, reply + "\n" + gone, {"output_source_unavailable": str((issue or {}).get("status") or "mismatch")}
        held = f"{label} masked output of this same run ({len(body)} chars, {len(rows)} lines, sha256 {planned['sha256']}) is retained"
        retained = {"output_source": {k: ref[k] for k in ("kind", "root", "path", "size", "sha256")}}
    except Exception as exc:  # noqa: BLE001 - the bounded views stand; the gap is said, never an address
        return summary, reply + "\n" + gone, {"output_source_unavailable": type(exc).__name__}
    try:  # the named call is this task's own dispatch: its bindings consulted per cut, never a read
        reader, paging, code, why = _offered_read(ctx, reader, task_artifact_dir_path(canonical_data_root(ctx), task_id, create=False) / ref["path"], rows, end)
    except Exception as exc:  # noqa: BLE001 - admission that cannot be established is not permission
        code, why = "admission_unknown", f"its admission could not be established ({type(exc).__name__})."
    if not code and redact_process_data(call := _read_call(reader)) != call:  # the advertised, bound arguments too
        code, why = "address_masked", "a selected value would alter its bound arguments."
    if code:  # the source and its ref stand: another reader may open it; this task's call would not read its tail
        return summary, reply + (f"\n{held} at {ref['path']!r} (artifact_store, output_source), but this task cannot read "
                                 f"its end through the named call: {why}"), {**retained, "output_source_call_unavailable": code}
    return summary, reply + f"\n{held}; read its end without rerunning: {call}; {paging}", retained


def _read_call(args):
    return f"read_file({', '.join(f'{key}={value!r}' for key, value in args.items())})"


def _offered_read(ctx, reader, target, rows, end, begin=None):
    """``(args, paging, code, reason)`` for the proposed ``reader``. ``args`` is that proposal as this task's dispatch
    would run it: the registry's Presence argument bindings and capability ceiling (``_presence_bound_args``) applied
    once, nothing refitted. On it then run the resource guard, the REAL ``read_file`` entry's public-argument
    preparation (``tool_resolution._prepare_public_builtin_args`` — no second kwargs enumeration, no registry built
    here), the dispatch's path normalization exactly as ``_execute_admitted_text`` runs it (for a read tool its only
    reachable effect is the in-place root/path rewrite these arguments then carry; the redirect it turns into a
    refusal is a write-tool shape), and only then ``read_file``'s own admission on the FULL prepared arguments as the
    handler calls it (profile, binding, Presence resource grants, runtime-data and protected paths, ``bucket`` and
    ``skill_name`` included). With no real ``read_file`` record registered there is no entry to prepare against and
    nothing establishes the dispatch: the consultation refuses (``admission_unknown``), it never skips onward. The
    same-target check compares the exact RESOLVED physical target after those full root checks: a root label the
    handler admits as an alias of the same file is allowed, a different file is not; the admission's normalized root
    is applied to the advertised arguments, because that is the label the handler reads. Then
    ``_render_line_slice``'s arithmetic over the retained ``rows``, never a read, decides whether that window
    delivers the last real character (``end``) and, given ``begin``, every one from it. An empty or whitespace-only
    range past it is no delivery: ``presence_window``. An argument refusal is the stable typed omission
    ``arg_refused`` and keeps the genuine retained source, never a fabricated call. ``paging`` names the window's
    effective start_line; earlier text is requested only as far as the bindings permit."""
    from ouroboros.tools import core, tool_resolution
    from ouroboros.tools.arg_feedback import ABSENT, read_end_spelling
    from ouroboros.tools.core_file_tools import (_coerce_line_window, _coerce_max_chars, _coerce_start_char,
                                                 read_admission)
    from ouroboros.tools.registry_core import _presence_bound_args
    from ouroboros.tools.registry_guards import _capability_resource_guard_result

    def said(refusal):
        return str(getattr(refusal, "text", refusal) or getattr(refusal, "code", "")).replace("⚠️ ", "").strip()

    args, refusal = _presence_bound_args(ctx, "read_file", dict(reader))
    if refusal:
        return reader, "", "presence_refused", said(refusal)
    if (refusal := _capability_resource_guard_result(ctx, "read_file", args)) is not None:
        return args, "", "dispatch_refused", said(refusal)
    entry = next((item for item in core.get_tools() if item.name == "read_file"), None)
    if entry is None:
        # No real tool record: nothing here prepared these arguments and nothing can run them — a refusal, never a
        # bypass of the skipped checks into an advertised call.
        return args, "", "admission_unknown", "read_file is not registered in this process's tool set."
    if arg_error := tool_resolution._prepare_public_builtin_args(entry, args, ctx=ctx):
        return args, "", "arg_refused", said(arg_error)
    tool_resolution._normalize_dispatch_path_args_result(ctx, "read_file", args)  # rewrites args in place, as dispatch reads them
    # A binding can supply an execution-only spelling. Consult the handler's own translation without a result
    # slot: a hypothetical refusal must not be published on this invocation. Keep the actual bound call intact.
    window = args.get("max_lines")
    if "end_line" in args or "end_char" in args:
        window, _, refusal = read_end_spelling(None, args, window, args.get("end_line", ABSENT), args.get("end_char", ABSENT))
        if refusal:
            return args, "", "arg_refused", said(refusal)
    root, binding, refusal = read_admission(ctx, args.get("root"), args.get("path"),
                                            bucket=str(args.get("bucket") or ""),
                                            skill_name=str(args.get("skill_name") or ""))
    if refusal is not None:
        return args, "", "read_refused", said(refusal)
    if root != args.get("root"):
        args["root"] = root  # advertise the normalized selector this admission resolved and the handler reads with
    if binding is None or pathlib.Path(binding.target_path).resolve() != pathlib.Path(target).resolve():
        return args, "", "target_changed", f"read_file resolves {getattr(binding, 'root', args.get('root'))}:{args.get('path')} to another file."
    # The span read_file delivers for exactly these arguments, in source characters (``_render_line_slice``).
    start, span = _coerce_line_window(args.get("start_line", 1), window)
    start = max(1, min(start, len(rows) + 1))
    stop = min(start + span - 1, len(rows))
    base, size = sum(map(len, rows[:start - 1])), sum(map(len, rows[start - 1:stop]))
    offset, budget = min(_coerce_start_char(args.get("start_char", 0)), size), _coerce_max_chars(args.get("max_chars"))
    delivered, reach = base + offset, base + (size if budget is None else min(size, offset + budget))
    changed = sorted(key for key in set(args) | set(reader) if args.get(key) != reader.get(key))
    if not delivered <= (end - 1 if begin is None else begin) < end <= reach:
        return args, "", "presence_window", (f"Presence argument bindings set {', '.join(changed)} for read_file; that window "
                                             f"(lines {start}-{stop}, characters {delivered}-{reach}) misses "
                                             + (f"this run's end at {end}." if begin is None else f"characters {begin}-{end}."))
    # Equality with the proposal proves no freedom (a binding may pin the proposed value), so the guidance is qualified.
    return args, (f"this window starts at start_line={start}; earlier characters or lines take another start_char or "
                  "start_line only where this task's bindings permit."), "", ""


SETTINGS_FILE_FIELD = "secret_files_from_settings"
SETTINGS_FILE_TOOL_SCHEMA = {
    "type": "object", "additionalProperties": {"type": "string"},
    "description": "Local macOS/Linux foreground only. Env var → Settings key; vars hold paths to owner-only files "
                   "removed on normal return. Incompatible with outputs/bytes_equal; not a sandbox.",
}
_SETTINGS_FILE_TOOLS = frozenset({"run_command", "run_script", "verify_and_record"})
_REFERENCE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")


def _settings_file_refs(raw):
    if raw is None:
        return {}
    if not isinstance(raw, dict) or any(not isinstance(v, str) or not _REFERENCE_NAME.fullmatch(v)
                                        for pair in raw.items() for v in pair):
        raise ValueError("secret_files_from_settings requires environment and Settings names")
    return raw


def _settings_file_bytes(value):
    if value.lstrip().startswith("-----BEGIN "):
        value = value.replace("\r\n", "\n").replace("\r", "\n")
        if not value.endswith("\n"):
            value += "\n"
    return value.encode("utf-8")


def _materialize_settings_files(ctx, values, encoded, held, kept):
    from ouroboros.session_scratch_allocation import foreground_settings_scratch

    workspace = held.enter_context(foreground_settings_scratch(ctx, kept))
    paths = {name: str(workspace / f"setting-{index}") for index, name in enumerate(encoded)}
    masked = [str(workspace.parent), workspace.parent.name]
    for name, data in encoded.items():
        saved, written = values[name], data.decode("utf-8")
        masked.extend((saved, written, saved.strip(), written.strip()))
        path = paths[name]
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
                raise OSError("private file permissions unavailable")
            stream.write(data)
    return paths, tuple(dict.fromkeys(part for part in masked if part))


def _settings_refusal(status, code, text):
    from ouroboros.tools.tool_result import ToolResult

    return ToolResult(status=status, code=code, text="⚠️ " + text,
                      meta={"process_not_started": True, "operation_outcome": "completed_no_effect"})


def settings_reference_refusal(ctx, name, arguments):
    """Why this call may not select its Settings references, or None: the ONE policy for both reference maps.

    Read before any model reads the call and again where the launch environment is prepared, from the call and the
    host's facts alone (shape, grant, backend, run kind, outputs): no Settings document is opened and no reference is
    resolved or echoed. An empty or absent map selects nothing and adds no condition."""
    from ouroboros import work_domain
    from ouroboros.shell_parse import verify_run_kind
    from ouroboros.workspace_executor import executor_ref_from_ctx, validate_process_env

    if name not in _SETTINGS_FILE_TOOLS and name != "start_service":
        return None
    try:
        file_refs = _settings_file_refs(arguments.get(SETTINGS_FILE_FIELD))
    except ValueError as exc:
        return _settings_refusal("error", "TOOL_ARG_ERROR", f"SECRET_FILES_INVALID: {exc}.")
    try:
        refs = validate_process_env(arguments.get("env_from_settings"))
    except ValueError as exc:
        return _settings_refusal("error", "TOOL_ARG_ERROR", f"TOOL_ARG_ERROR ({name}): env_from_settings: {exc}")
    if not refs and not file_refs:
        return None
    if name == 'run_script' and 'tools' in arguments:
        return _settings_refusal('blocked', 'RUN_SCRIPT_BLOCKED',
                                 'Run scripts with Settings secrets separately from tools.')
    if not settings_environment_allowed(ctx):
        return _settings_refusal("blocked", "ACCESS_BLOCKED", (
            "SERVICE_ENV_REFERENCE_BLOCKED: this task cannot select settings-backed service environment. A root task "
            "can start the service; existing literal environment and configured MCP access remain available."
        ) if name == "start_service" else (
            "PROCESS_ENV_REFERENCE_BLOCKED: this task cannot select settings-backed process environment."))
    run_kind = name != "verify_and_record" or bool(verify_run_kind(arguments))
    if file_refs:
        executor = executor_ref_from_ctx(ctx)
        if (name == "start_service" or os.name != "posix" or sys.platform not in {"darwin", "linux"}
                or work_domain.managed() or (executor is not None and executor.kind != "local")):
            return _settings_refusal("unavailable", "CAPABILITY_UNAVAILABLE", (
                "SECRET_FILES_UNAVAILABLE: requires a native local macOS/Linux foreground command."))
        if arguments.get("outputs") or not run_kind or (name == "verify_and_record" and str(
                arguments.get("expected_match") or "").strip().lower() == "bytes_equal"):
            return _settings_refusal("error", "TOOL_ARG_ERROR", (
                "SECRET_FILES_INCOMPATIBLE: requires a run kind without outputs or bytes_equal."))
        if refs.keys() & file_refs.keys():
            return _settings_refusal("error", "TOOL_ARG_ERROR", (
                "SECRET_FILES_INVALID: secret_files_from_settings and env_from_settings must use disjoint names."))
    if refs and not run_kind:
        return _settings_refusal("error", "TOOL_ARG_ERROR", (
            f"TOOL_ARG_ERROR ({name}): env_from_settings applies only to run-kind verification"))
    return None


def _prepare_process_environment(ctx, name, arguments, held, kept):
    """The launch environment of an already authorized (and, through the registry, assessed) call."""
    from ouroboros.config import load_settings, selection_settings
    from ouroboros.session_scratch import ScratchPlaceRefused
    from ouroboros.workspace_executor import resolve_process_env

    if (refusal := settings_reference_refusal(ctx, name, arguments)) is not None:
        return None, refusal
    file_refs, refs = arguments.get(SETTINGS_FILE_FIELD) or {}, arguments.get("env_from_settings") or {}
    if not refs and not file_refs:
        return ({}, ()), None
    try:
        settings = selection_settings(settings_reader=load_settings)
        try:
            env, masked = resolve_process_env(None, refs, settings=settings)
        except ValueError as exc:  # the env map's own gap, whatever else the call selects
            return None, _settings_refusal("error", "TOOL_ARG_ERROR", f"TOOL_ARG_ERROR ({name}): {exc}")
        if file_refs:
            try:
                values, _ = resolve_process_env(None, file_refs, settings=settings)
                encoded = {key: _settings_file_bytes(value) for key, value in values.items()}
            except ValueError:  # its own words may quote the value
                return None, _settings_refusal("error", "TOOL_ARG_ERROR", (
                    "SECRET_FILES_INVALID: check the named Settings."))
            paths, forms = _materialize_settings_files(ctx, values, encoded, held, kept)
            env, masked = {**env, **paths}, tuple(dict.fromkeys((*masked, *forms)))
        return (env, masked), None
    except Exception as exc:
        if not file_refs:
            raise
        # Another error's own words may quote the value; the system's text of its number cannot.
        number = getattr(exc, "errno", None)
        reason = str(exc) if isinstance(exc, ScratchPlaceRefused) else type(exc).__name__ + (
            f": {os.strerror(number)}" if isinstance(number, int) else "")
        return None, _settings_refusal("error", "TOOL_ERROR", (
            "SECRET_FILES_PREPARATION_FAILED: the command did not run, "
            f"its private files could not be made ({reason})."))


@contextlib.contextmanager
def process_environment_scope(ctx, name, arguments, *, cleanup_errors=None):
    """One current Settings selection at dispatch, shared by nested launchers."""
    prior = getattr(_process_facts_tls, "environment", None)
    old_runtime = getattr(_process_facts_tls, "runtime_provenance", None)
    kept = cleanup_errors if cleanup_errors is not None else []
    try:
        with contextlib.ExitStack() as held:
            prepared, error = prior, None
            if prior is None:
                if name in _SETTINGS_FILE_TOOLS or (name == "start_service" and SETTINGS_FILE_FIELD in arguments):
                    prepared, error = _prepare_process_environment(ctx, name, arguments, held, kept)
                _process_facts_tls.runtime_provenance = None
            _process_facts_tls.environment = prepared
            yield error
    finally:
        _process_facts_tls.environment = prior
        _process_facts_tls.runtime_provenance = old_runtime
        if kept:
            logging.getLogger(__name__).warning("Settings scratch cleanup was not confirmed (%s).", kept[0])


SETTINGS_FILE_CLEANUP_NOTE = ("\n\n⚠️ SECRET_FILE_CLEANUP_FAILED: cleanup was not confirmed; "
                              "settings files may remain under the existing scratch owner.")
_SETTINGS_RECORD_CLEANUP_NOTE = ("\n\n⚠️ SECRET_FILE_CLEANUP_FAILED: scratch bookkeeping cleanup was not confirmed; "
                                "no settings files remain in the allocated workspace.")


def note_settings_file_cleanup(outcome, kept, *, preparation_refused=False):
    """Annotate after unwinding: process exit and scratch release are separate facts."""
    if not kept and not preparation_refused:
        return outcome
    from ouroboros.tools.tool_result import ToolResult, _replace_tool_result

    files_unconfirmed = "files_unconfirmed" in kept
    suffix = SETTINGS_FILE_CLEANUP_NOTE if files_unconfirmed else _SETTINGS_RECORD_CLEANUP_NOTE if kept else ""
    if not isinstance(outcome, ToolResult):
        return str(outcome) + suffix
    facts = {"settings_file_cleanup": kept[0]} if kept else {}
    if preparation_refused:
        facts.update(process_not_started=True,
                     operation_outcome="unknown" if files_unconfirmed else "completed_no_effect")
    elif files_unconfirmed and outcome.meta.get("operation_outcome") == "completed_no_effect":
        facts["operation_outcome"] = "unknown"
    return _replace_tool_result(outcome, text=outcome.text + suffix, meta_updates=facts)


def _attach_runtime_selection_header(text: str, provenance) -> str:
    """Place a real selected runtime as a concise plain-text header line before child output; omit empty stubs."""
    if not isinstance(provenance, dict) or not provenance.get("selected_path"):
        return text
    details = ", ".join(p for p in (str(provenance.get("source") or ""), str(provenance.get("version") or "")) if p)
    header = f"Runtime selection: {provenance['selected_path']}" + (f" ({details})" if details else "")
    if text.startswith("exit_code="):
        first, sep, rest = text.partition("\n")
        return f"{first}\n{header}" + (f"\n{rest}" if sep else "")
    if text.startswith("verify_and_record "):
        first, sep, rest = text.partition("\n")
        if ". Receipt recorded." in first:
            first = first.replace(". Receipt recorded.", f" [{header}]. Receipt recorded.", 1)
        else:
            first = f"{first}\n{header}"
        return first + (f"\n{rest}" if sep else "")
    if "\nSTDOUT:" in text:
        return text.replace("\nSTDOUT:", f"\n{header}\nSTDOUT:", 1)
    return f"{text}\n\n{header}"


def process_environment_tool(handler):
    """Also support direct helpers; mask before the registry persists results."""
    name = {"_run_shell": "run_command", "_run_script": "run_script", "_verify_and_record": "verify_and_record"}[handler.__name__]

    def invoke_prepared(ctx, *args, cleanup_errors, **kwargs):
        from ouroboros.model_wait import ModelWaitInterrupted
        from ouroboros.owner_pause import OwnerPauseRefused
        from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, _published_tool_result, _replace_tool_result
        from ouroboros.usage_accounting import UsageAccountingError

        arguments = dict(kwargs)
        if name == "verify_and_record" and args:
            arguments.setdefault("contract_kind", args[0])
        with process_environment_scope(ctx, name, arguments, cleanup_errors=cleanup_errors) as error:
            if error is not None:
                return error  # publish only after the cleanup outcome is known
            try:
                result = handler(ctx, *args, **kwargs)
            except (OwnerPauseRefused, ModelWaitInterrupted, UsageAccountingError):
                raise
            except Exception as exc:
                message = str(exc)
                masked = redact_process_data(message)
                if masked != message or selected_process_secrets():
                    raise RuntimeError(masked) from None
                raise
            published = _published_tool_result(ctx, None)
            text = redact_process_data(result)
            provenance = getattr(_process_facts_tls, "runtime_provenance", None)
            if provenance:
                text = _attach_runtime_selection_header(text, provenance)
            if isinstance(published, ToolResult) and published.text == result:
                text = _publish_tool_result(ctx, _replace_tool_result(published, text=text,
                    meta_updates=redact_process_data(dict(published.meta))))
            return text

    @functools.wraps(handler)
    def invoke(ctx, *args, **kwargs):
        from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, _published_tool_result

        kept = []
        text = invoke_prepared(ctx, *args, cleanup_errors=kept, **kwargs)
        if isinstance(text, ToolResult):
            return _publish_tool_result(ctx, note_settings_file_cleanup(text, kept, preparation_refused=True))
        if not kept:
            return text
        published = _published_tool_result(ctx, None)
        if isinstance(published, ToolResult) and published.text == text:
            return _publish_tool_result(ctx, note_settings_file_cleanup(published, kept))
        return note_settings_file_cleanup(text, kept)
    return invoke


def _script_source(ctx):
    """``(meta fact, sentence)`` for where this call's script text survives; never raises.

    The loop persisted the call's full redacted arguments, script included, before
    dispatch. That record is cited, never copied again; its absence or a failed
    lookup changes only this note, never the outcome it is attached to.
    """
    from ouroboros.tool_call_log import current_args_source
    from ouroboros.presence_authority import PRESENCE_OWN_WORK_SCOPE, presence_caller_binding

    try:
        source = current_args_source()
        ref = source.get("args_source_ref")
        if source.get("args_source_status") == "ready" and isinstance(ref, dict) and ref.get("call_id") and ref.get("sha256"):
            task_id = str(getattr(ctx, "task_id", "") or "")
            if not task_id:
                status = "unavailable:task_identity"
                return {"status": status}, f"retention is unavailable or unknown ({status})"
            arguments = {
                "task_id": task_id,
                "call_id": str(ref["call_id"]), "manifest_sha256": str(ref["sha256"]),
            }
            if presence_caller_binding(ctx) is not None:
                arguments["presence_scope"] = PRESENCE_OWN_WORK_SCOPE
            source_read = {"tool": "get_task_result", "arguments": arguments}
            fact = {
                "status": "ready", "call_id": str(ref["call_id"]),
                "sha256": str(ref["sha256"]), "source_read": source_read,
            }
            rendered = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
            return fact, f"its redacted source is get_task_result({rendered})"
        status = str(source.get("args_source_status") or "no dispatch record for this call")
    except Exception as exc:  # observational: the outcome stands
        status = f"unavailable:{type(exc).__name__}"
    if status == "no dispatch record for this call":
        # A direct call outside loop dispatch positively has no retained
        # dispatch record.  Preserve that established compatibility wording;
        # failures while looking up or persisting a record remain unknown.
        return {"status": status}, f"its text was not retained ({status})"
    return {"status": status}, f"retention is unavailable or unknown ({status})"


def _publish_script_source(ctx, before, after, fact):
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, _published_tool_result, _replace_tool_result

    published = _published_tool_result(ctx, None)
    if isinstance(published, ToolResult) and published.text == before:
        return _publish_tool_result(ctx, _replace_tool_result(published, text=after, meta_updates={"script_source": fact}))
    return after


def wrap_script_result(ctx, result, audit_note, script_path, note_meta=None):
    """Close a run_script result with where its script text survives the removed temp file."""
    from ouroboros.tools.tool_result import _wrap_run_script_process_result

    fact, held = _script_source(ctx)
    try:
        removed = "temporary file cleanup failed" if pathlib.Path(script_path).exists() else "temporary file removed after the run"
    except OSError:
        removed = "temporary file state unknown"
    wrapped = _wrap_run_script_process_result(ctx, result, audit_note, f"{script_path} ({removed}; {held})", note_meta)
    return _publish_script_source(ctx, wrapped, wrapped, fact)


def script_refusal_with_source(ctx, refusal):
    """A run_script refused before any process started: no script file or effect is
    claimed, only where the requested script text survives."""
    fact, held = _script_source(ctx)
    return _publish_script_source(ctx, refusal, f"{refusal}\n# script_source: nothing ran; {held}", fact)


def selected_process_environment():
    prepared = getattr(_process_facts_tls, "environment", None)
    return prepared[0] if prepared is not None else {}


def selected_process_secrets():
    """The selected Settings values of this scope's launch environment: the one reader of the values both maskers use."""
    prepared = getattr(_process_facts_tls, "environment", None)
    return prepared[1] if prepared is not None else ()


def process_path_for_cwd(path, cwd):
    """Resolve PATH search entries against the child cwd, preserving lexical paths."""
    return os.pathsep.join(
        str(pathlib.Path(part) if pathlib.Path(part).is_absolute() else pathlib.Path(cwd) / part)
        for part in path.split(os.pathsep)
    )


def record_runtime_selection(ctx, argv, cwd, environment):
    """Non-executing provenance over the actual launch environment; never rewrite argv."""
    from ouroboros.workspace_executor import executor_ref_from_ctx, map_host_path

    trace = getattr(ctx, "_active_interpreter_resolution", None)
    requested = str(getattr(trace, "requested_interpreter", "") or (argv[0] if argv else ""))
    name = pathlib.Path(requested).name.lower()
    python = getattr(trace, "family", "") == "python" or name.startswith("python")
    wrapper = name in {"env", "sh", "bash", "zsh", "dash", "cmd", "cmd.exe", "powershell", "pwsh"}
    if not python and not wrapper:
        return
    executor = executor_ref_from_ctx(ctx)
    remote = False
    if executor is not None and executor.kind != "local":
        try:
            map_host_path(executor, pathlib.Path(cwd))
            remote = True
        except ValueError:
            pass
    selected = ""
    source = str(getattr(trace, "environment", "") or "explicit")
    unknown = ""
    if wrapper:
        source, unknown = "wrapper", "runtime inside wrapper not inspected"
    elif remote:
        source, unknown = "backend_path", "physical backend executable not reported"
    else:
        spelling = str(argv[0])
        if os.path.dirname(spelling):
            candidate = pathlib.Path(spelling)
            candidate = candidate if candidate.is_absolute() else pathlib.Path(cwd) / candidate
            if candidate.is_file() and os.access(candidate, os.X_OK):
                selected = os.path.abspath(candidate)  # lexical venv path, not realpath
        else:
            path = process_path_for_cwd(environment.get("PATH", os.defpath), cwd)
            selected = shutil.which(spelling, path=path) or ""
            source = "PATH" if not trace or not trace.changed else source
        if not selected:
            unknown = "executable not established on the launch PATH"
    _process_facts_tls.runtime_provenance = redact_process_data({
        "requested": requested, "selected_path": selected or None, "source": source,
        "unknown_reason": unknown, "version": getattr(trace, "runtime_version", "") or None,
    })


def signal_name_for_returncode(returncode) -> str:
    """POSIX signal name for a NEGATIVE subprocess returncode, '' otherwise.

    SSOT for the signal-name derivation: the shell result renderer, the typed
    process facts, and the verify_and_record receipt all read this one helper so
    a killed child is named identically everywhere. Windows residual (disclosed,
    not faked): a killed process there reports a large POSITIVE exit code (e.g.
    0xC0000005), so no signal name can be derived and this returns '' —
    signal-death naming is POSIX-only.
    """
    try:
        rc = int(returncode)
    except (TypeError, ValueError):
        return ""
    if rc >= 0:
        return ""
    return posix_signal_name(abs(rc))


_process_facts_tls = threading.local()


@contextlib.contextmanager
def process_facts_handoff(function):
    """Bridge this invocation's channel to its joined handler executor.

    The admitted environment is a snapshot, not a request to resolve Settings
    again. Only the joined invocation returns its measured facts to the loop.
    """
    fields = ("environment", "runtime_provenance", "facts")
    state = {key: getattr(_process_facts_tls, key, None) for key in fields}
    def invoke(*args, **kwargs):
        prior = {key: getattr(_process_facts_tls, key, None) for key in fields}
        try:
            for key, value in state.items():
                setattr(_process_facts_tls, key, value)
            return function(*args, **kwargs)
        finally:
            state.update({key: getattr(_process_facts_tls, key, None) for key in fields})
            for key, value in prior.items():
                setattr(_process_facts_tls, key, value)
    try:
        yield invoke
    finally:
        for key in ("facts", "runtime_provenance"):
            setattr(_process_facts_tls, key, state[key])

# The complete typed fact family this channel owns. When typed facts exist for
# a call, they are authoritative for EVERY member — including the ABSENCE of a
# member (a typed publication without ``signal`` means the child was not
# signal-killed, however much the child's own stdout may spell ``signal=...``).
# ``timed_out`` / ``killed_by_host`` / ``pre_exec_failure`` are the members that
# exist precisely where an exit code does NOT: a child the host killed on its
# deadline, a child the host killed for any other reason (output cap, abandoned
# validator), and a child that never reached exec at all. They are what makes
# the honest "no exit code" cases legible instead of silent — and they are the
# ONLY signal-death-shaped fact a Windows kill can carry, because
# ``TerminateProcess`` leaves a large POSITIVE exit status and no POSIX signal
# number, so the partition below can name nothing there (declared residual).
PROCESS_FACT_KEYS = (
    "exit_code",
    "signal",
    "duration_ms",
    "resolved_runtime",
    "runtime_provenance",
    "timed_out",
    "killed_by_host",
    "pre_exec_failure",
    "ws_relay_failures",
    "memory_oom",
)


def active_resolved_runtime(ctx) -> str:
    """Stream-A seam (node-runtime sprint): the interpreter resolver (python
    pre-dispatch; node post-gates) sets ``ctx._process_resolved_runtime`` to
    the ABSOLUTE physical
    executable it substituted for this call — set ONLY when execution runs
    something other than the literal recorded argv (an argv rewrite or an
    emergency PATH prepend), scoped to the handler invocation exactly like
    ``ctx._active_python_resolution``. Absent/empty means the argv executed as
    written. Read here so the typed result_meta and the verify_and_record
    receipt disclose the same fact from the same slot."""
    try:
        return str(getattr(ctx, "_process_resolved_runtime", "") or "").strip()
    except Exception:
        return ""


def publish_process_facts(
    *, returncode=None, started_ts: float, resolved_runtime: str = "",
    timed_out: bool = False, killed_by_host: bool = False,
    pre_exec_failure: str = "", ws_relay_failures=None, memory_oom=None,
) -> Dict[str, object]:
    """Publish this thread's typed process facts for the in-flight process tool.

    ``duration_ms`` is always recorded; ``exit_code``/``signal`` only when the
    child actually returned a code (a timeout or a pre-exec failure has none).
    ``timed_out`` says the command wait timed out, independently of ``killed_by_host`` (the caller's termination
    action, never proof of exit). ``pre_exec_failure`` carries the platform's exception class for a child that
    never started. An observed POSIX signal comes from the exit code, never from either flag; Windows has no
    POSIX signal to report. Returns the facts it published.
    """
    facts: Dict[str, object] = {
        "duration_ms": max(0, int((time.monotonic() - float(started_ts)) * 1000)),
    }
    if timed_out:
        facts["timed_out"] = True
    if killed_by_host:
        facts["killed_by_host"] = True
    if pre_exec_failure:
        facts["pre_exec_failure"] = str(pre_exec_failure)[:120]
    if returncode is not None:
        try:
            facts["exit_code"] = int(returncode)
        except (TypeError, ValueError):
            pass
        else:
            name = signal_name_for_returncode(returncode)
            if name:
                facts["signal"] = name
    if resolved_runtime:
        facts["resolved_runtime"] = resolved_runtime
    # Child-reported delivery diagnostics cannot author measured exit/kill facts.
    # Only fixed categories and positive integer counts cross this boundary;
    # message text, URLs, tokens and arbitrary child metadata never do.
    if isinstance(ws_relay_failures, dict):
        failures = {
            key: ws_relay_failures[key]
            for key in ("missing_transport", "rate_limited", "http_client_error",
                        "http_server_error", "http_error", "transport_error")
            if type(ws_relay_failures.get(key)) is int and ws_relay_failures[key] > 0
        }
        if failures:
            facts["ws_relay_failures"] = failures
    # The kernel's own OOM counts for this command's memory leaf (``command_memory.outcome``): fixed
    # keys, integer counts and booleans, None where unread. Separate observations, never a verdict.
    if isinstance(memory_oom, dict):
        observed = {key: memory_oom[key] for key in ("victim_in_leaf", "leaf_local_oom", "commands_local_oom", "unknown")
                    if key in memory_oom and (memory_oom[key] is None or type(memory_oom[key]) in (bool, int))}
        if observed:
            facts["memory_oom"] = observed
    if provenance := getattr(_process_facts_tls, "runtime_provenance", None):
        facts["runtime_provenance"] = provenance
    facts = redact_process_data(facts)
    _process_facts_tls.facts = facts
    # Returned so a producer that ALSO discloses these facts elsewhere (the
    # verify_and_record receipt) copies the published ones instead of deriving
    # its own second time — one derivation, two disclosures.
    return dict(facts)


def consume_last_process_facts() -> "Dict[str, object] | None":
    """Read-and-CLEAR the typed process facts published on this thread.

    Called by loop_tool_execution: once defensively before dispatching a
    process tool (drops stale facts) and once after, to merge the fresh facts
    into the call's ``result_meta``. Returns ``None`` when nothing was
    published (e.g. an argument-error path where no process ran)."""
    facts = getattr(_process_facts_tls, "facts", None)
    _process_facts_tls.facts = None
    return facts if isinstance(facts, dict) else None


def _memory_reason(fact: dict) -> str:
    """A human reading of the kernel's OOM counts for the command's memory group. The group's kill and the
    command's own exit status are separate observations: the kill may have taken any process of the group
    (a descendant, or all of them), so it is never attributed to the process whose status is reported."""
    seen = []
    if fact.get("victim_in_leaf"):
        seen.append("the kernel recorded an out-of-memory kill in its memory group (any process of the group)")
    elif fact.get("victim_in_leaf") is False:
        seen.append("no kill in its memory group was recorded")
    if fact.get("commands_local_oom"):
        seen.append(f"{fact['commands_local_oom']} out-of-memory event(s) hit the commands group")
    if fact.get("unknown"):
        seen.append("the kernel's memory events could not all be read")
    return "memory: " + "; ".join(seen or ["no out-of-memory event recorded"])


def describe_returncode(returncode: int, *, cwd=None, binding=None,
                        lived_ms: "int | None" = None, resolved_runtime: str = "", memory_oom=None) -> str:
    """Render a return code with signal details when applicable.

    On a SIGNAL death the caller may disclose the child's lifetime (a
    millisecond count names the kernel-kill incident class) and the physical
    runtime that actually ran (T11); non-signal renderings are unchanged.
    ``binding`` is any resolved resource binding (root/source/skill_name).
    """
    suffix: list = []
    signal_name = signal_name_for_returncode(returncode)
    if signal_name:
        suffix.append(f"signal={signal_name}")
        if lived_ms is not None:
            suffix.append(f"lived={lived_ms}ms")
        if resolved_runtime:
            suffix.append(f"runtime={resolved_runtime}")
    if isinstance(memory_oom, dict) and (signal_name == "SIGKILL" or memory_oom.get("victim_in_leaf")):
        suffix.append(_memory_reason(memory_oom))  # after the leader's own signal; a group kill may end a plain exit too
    if cwd is not None:
        suffix.append(f"cwd={pathlib.Path(cwd).resolve(strict=False)}")
    rendered_suffix = f" ({', '.join(suffix)})" if suffix else ""
    target_suffix = ""
    if binding is not None:
        target = [f"root={binding.root}", f"source={binding.source}"]
        if binding.skill_name:
            target.append(f"skill={binding.skill_name}")
        target_suffix = "; " + ", ".join(target)
    return f"exit_code={returncode}{rendered_suffix}{target_suffix}"


def _format_process_output(stdout: str, stderr: str) -> str:
    """Mask each stream before joining it. Whole text goes to the exact-source delivery, which bounds only the view."""
    stdout_text = redact_process_data(str(stdout or ""), stream=True)
    stderr_text = redact_process_data(str(stderr or ""), stream=True)
    parts = []
    if stdout_text.strip():
        parts.append(f"STDOUT:\n{stdout_text}")
    if stderr_text.strip():
        parts.append(f"STDERR:\n{stderr_text}")
    return "\n\n".join(parts) if parts else "STDOUT:\n(empty)"


def _publish_finished_process_facts(ctx, res, started_ts) -> int:
    """Publish typed facts for a returned child; return its measured lifetime in ms."""
    lived_ms = max(0, int((time.monotonic() - started_ts) * 1000))
    publish_process_facts(returncode=getattr(res, "returncode", None), started_ts=started_ts,
                          resolved_runtime=active_resolved_runtime(ctx), memory_oom=getattr(res, "memory_oom", None))
    return lived_ms


def _service_memory_note() -> str:
    """Where commands get their own memory group, a service does not: say so beside the advice to start one."""
    from ouroboros import command_memory

    return (" (a service has no memory group of its own here: a runaway one can take the room of the whole runtime)"
            if command_memory.isolating() else "")


def _publish_unfinished_process_facts(ctx, started_ts, *, timed_out=False, spawn_error=None, killed=False,
                                      memory_oom=None, kill_requested=None) -> None:
    """The child's missing return code, a timeout, a Stop and a pre-exec refusal are separate facts.

    An OSError at spawn (or a memory refusal) names a pre-exec cause; an error around execution does not.
    Existing timeout and Stop producers may not carry a request receipt. A retained witness that refused a signal
    must not be reported as a host kill. Kernel OOM is independent of the host's request.
    """
    publish_process_facts(started_ts=started_ts, resolved_runtime=active_resolved_runtime(ctx), timed_out=timed_out,
                          killed_by_host=kill_requested is not False and (timed_out or killed),
                          pre_exec_failure=(type(spawn_error).__name__
                                            if isinstance(spawn_error, OSError)
                                            or getattr(spawn_error, "memory_oom", None) else ""),
                          memory_oom=memory_oom or getattr(spawn_error, "memory_oom", None))
