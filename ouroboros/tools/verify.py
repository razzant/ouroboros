"""verify_and_record — the host runs the agent's declared verification check and
writes a durable, host-attested receipt (FR3 verify-before-done).

One call runs the check AND attests the result, so it replaces the run the agent
would have done anyway (≈ zero extra rounds). The contract KIND is agent-declared
(LLM-first, P5 — the host never infers from prose whether a machine-checkable
contract exists); the host only executes and attests what it can. Receipts feed
the verification ledger; an executed check after the result's last change examines it
(``outcomes.result_unexamined``), while a declaration or a confirmed path is recorded as
what it is and leaves the receipt_absent detail standing.
"""

from __future__ import annotations

import json
import pathlib
import shlex
import subprocess
import time
from typing import Any, List, NamedTuple

from ouroboros._outcome_receipts import (
    CHECK_RENDERING_DECLARED_TEXT,
    CHECK_RENDERING_SHLEX_JOIN,
    ComparisonCause,
    receipt_inconclusive_facts,
)
from ouroboros.config import VERIFICATION_CMP_TIMEOUT_SEC
from ouroboros.outcome_receipt_store import ZERO_RUN_WRITE_DECISIONS
from ouroboros.outcomes import append_verification_receipt
from ouroboros.platform_layer import bootstrap_process_path
from ouroboros.process_interpreters import (
    active_node_resolution,
    apply_env_path_prepend,
    interpreter_path_overlay,
)
from ouroboros.shell_parse import (
    POSIX_SHELL_HEADS, VERIFY_RUN_KINDS, normalize_check_argv, normalize_verification_kind, shell_tokens_typed,
)
from ouroboros.tool_access import (
    ResolvedResourceBinding,
    active_tool_profile,
    build_resolved_resource_binding,
    canonical_data_root,
)
from ouroboros.tools.registry import ToolContext, ToolEntry, active_repo_dir_for
from ouroboros.tools.process_facts import (
    SETTINGS_FILE_FIELD, SETTINGS_FILE_TOOL_SCHEMA, active_resolved_runtime, check_output_views,
    masked_process_or_withheld, process_environment_tool, publish_process_facts,
    receipt_line_safe, redact_process_data, record_runtime_selection, selected_process_environment,
)
from ouroboros.tools.shell_process import CommandAdmissionClosed, CommandStopped, _oom_note, command_start_refusal, command_timeout_for_call, start_refused_result, turn_stop_reader
from ouroboros.utils import path_for_prose, sha256_text, utc_now_iso

# The typed process facts a run-kind receipt DISCLOSES (D6/R4). `duration_ms` —
# always, for every run-kind check: a 9ms SIGKILL and a 5-minute honest red are
# different facts. `signal` — the POSIX name of the signal that killed the check
# (returncode < 0), so a killed verification is distinguishable in the store
# (Windows reports large positive codes and gets no name — declared residual,
# see process_facts.signal_name_for_returncode). `resolved_runtime` — present
# ONLY when execution ran something other than the literal recorded check
# (Stream-A resolver seam); its absence means the recorded argv is exactly what
# executed. `timed_out` — true on `TimeoutExpired` (never Stop now): the wait expired
# and no comparison ran. The flag does not confirm process exit.
# The channel publishes MORE than this (`killed_by_host` and `exit_code` stay in the
# call's result_meta; the receipt records `returncode` itself), so the receipt keeps
# these six keys — `duration_ms`, `signal`, `timed_out`, `resolved_runtime`, `runtime_provenance`,
# `memory_oom` (the memory leaf's OOM facts) — copied from the one publication, on timeout/Stop as on completion.
_RECEIPT_PROCESS_KEYS = ("duration_ms", "signal", "timed_out", "resolved_runtime", "runtime_provenance", "memory_oom")
# The `no_visible_machine_contract` receipt carries the agent's OWN stated proxy and
# residual risk — decision-shaping cognitive evidence a reviewer reads, so it goes
# through the same disclosed bound as every other durable receipt field.
_RECEIPT_DECLARED_SUMMARY_CAP = 1000


def _bounded(text: Any, cap: int) -> str:
    # Raw output remains available to expected-match evaluation. Only this
    # diagnostic copy is masked, before a bound could expose a secret fragment.
    t = redact_process_data(str(text or "")).strip()
    if len(t) <= cap:
        return t
    return t[:cap] + f"\n…[truncated {len(t) - cap} of {len(t)} chars]"


def _interrupted_check(ended: BaseException, timeout: Any, *, started_ts: float, resolved_runtime: str) -> tuple:
    """``(why, output, facts)`` of a check that never returned: its timeout, or Stop now of an in-process turn
    (``CommandStopped``), whose host kill is claimed only once its exit was observed. A stopped check's output is
    the text captured at Stop (an observed exit does not prove it is all the process wrote); a timeout's is what its
    wait handed back with it (``TimeoutExpired.stdout/.stderr``, decoded). A wait whose reads returned neither stream
    (``communicate_or_stop``) gives ``None``: whether the check wrote anything is unknown, never "no output".
    The receipt and the reply show the captured ``(stdout, stderr)`` masked and bounded (``check_output_views``).
    The process facts are published once, as for a completed run."""
    stopped = isinstance(ended, CommandStopped)
    why = (f"check ended by Stop now; its exit was {'observed' if ended.exit_observed else 'NOT observed'}"
           if stopped else f"check timed out after {timeout}s") + _oom_note(ended)
    streams = ((ended.output, ended.stderr) if stopped else
               [b.decode("utf-8", errors="replace") if isinstance(b, (bytes, bytearray)) else b
                for b in (getattr(ended, "stdout", None), getattr(ended, "stderr", None))])
    out, err = (str(s or "") for s in streams)
    output = None if not stopped and streams == [None, None] else (out, err)  # each stream masked on its own
    killed = (not stopped or ended.exit_observed) and getattr(ended, "kill_requested", None) is not False
    facts = publish_process_facts(started_ts=started_ts, resolved_runtime=resolved_runtime, timed_out=not stopped,
                                  killed_by_host=killed, memory_oom=getattr(ended, "memory_oom", None))
    return why, output, facts


def _criterion_source_note(receipt: dict) -> str:
    """Format criterion_source provenance for recorded verification verdicts: whose criterion, not who wrote the check."""
    c_src = str(receipt.get("criterion_source") or "")
    return ("; criterion_source=agent_defined (default when undeclared)"
            if c_src == "agent_defined" else (f"; criterion_source={c_src}" if c_src else ""))


def _publish_verification(ctx: ToolContext, text: str, receipt: dict, *, compared: bool,
                          detail: str = "", operation_unknown: bool = False) -> str:
    """Publish the recorded criterion verdict beside the call's own outcome (#1585).

    The verification fact requires a durable receipt. Its ``status`` is pass/fail for
    a run or a file observation; exit, signal and timeout stay on the process-facts channel.
    ``matched`` is published only where a comparison was evaluated (``compared``): never
    for a timeout, a check with no ``expected``, or bytes_equal without a byte verdict.
    New receipts store null in these cases; historical records stay unchanged. The
    ``detail`` then names the refused operand, missing file or cmp failure. A handled
    FAIL keeps the legacy call status, separately from the executor's completion fact.
    """
    from ouroboros.tools.tool_result import LegacyTextResultAdapter, _publish_tool_result, _replace_tool_result

    fact = {key: receipt[key] for key in ("status", "contract_kind", "expected_match", "check_rendering",
                                          "criterion_id", "criterion_source") if receipt.get(key)}
    fact.update(check=_bounded(receipt.get("check"), 200), receipt_ts=receipt["ts"])
    if receipt["contract_kind"] == "artifact_observation":
        fact["paths_named"] = bool(receipt["paths"])
    if compared:
        fact["matched"] = bool(receipt["matched"])
    else:
        fact.update(receipt_inconclusive_facts(receipt))
    if detail:
        fact["detail"] = _bounded(detail, 300)
    meta = {"verification": fact}
    if operation_unknown:
        meta["operation_outcome"] = "unknown"
    typed = LegacyTextResultAdapter.from_text("verify_and_record", text)
    return _publish_tool_result(ctx, _replace_tool_result(typed, meta_updates=meta))


def _receipt_custody_failure(kind: str, detail: str = "", *, operation_unknown: bool = False) -> str:
    suffix = f" Observed result: {detail}" if detail else ""
    readback = "check the receipt log"
    if operation_unknown:
        readback += " and inspect the executor's state"
    return (
        f"⚠️ TOOL_ERROR (verify_and_record): receipt_custody_failed for {kind}; "
        "the check/observation may have run, but the receipt write was not confirmed. "
        f"Before considering another attempt, {readback}.{suffix}"
    )


def _record_run_check(ctx, receipt, reply, *, compared, detail, observed, shown) -> str:
    """Settle the invocation separately from the verdict, even when receipt custody fails."""
    operation_unknown = (receipt.get("check_unconfirmed") is True
                         or receipt.get("comparison_cause") in ("timeout", "unconfirmed"))
    if append_verification_receipt(getattr(ctx, "drive_root", None), str(getattr(ctx, "task_id", "") or ""),
                                   redact_process_data(receipt)):
        return _publish_verification(ctx, reply, receipt, compared=compared, detail=detail,
                                     operation_unknown=operation_unknown)
    text = _receipt_custody_failure(receipt["contract_kind"], observed, operation_unknown=operation_unknown) + f"\n\n{shown}"
    from ouroboros.tools.tool_result import _publish_process_result

    return _publish_process_result(ctx, "TOOL_ERROR", text, meta={"operation_outcome": "unknown"} if operation_unknown else None)


_RUN_KINDS = VERIFY_RUN_KINDS
_CONTRACT_KINDS = (*_RUN_KINDS, "artifact_observation", "no_visible_machine_contract", "delegation_zero_run")
# WRITE vocabulary only — hydration reads keep historical "complete" valid
# through ZERO_RUN_READ_DECISIONS in the same SSOT module.
_ZERO_RUN_DECISIONS = ZERO_RUN_WRITE_DECISIONS
# How `expected` is matched against the check output. `substring` is the DEFAULT
# and keeps the historical behavior byte-identical when the param is omitted.
# `bytes_equal` (v6.60.0) compares TWO FILES byte-for-byte (artifact_paths[0] vs
# artifact_paths[1]) after the optional check — the golden-file / migration-parity
# shape — recording a bounded hexdump of the first divergence in the receipt.
_EXPECTED_MATCH_KINDS = ("substring", "exact", "exact_line", "json_equals", "bytes_equal")


def _verification_command(kind: str, check: Any, *, echo_check: bool = True) -> tuple[list[str] | None, str]:
    """Return the required argv or its refusal. A non-run kind needs neither."""
    if kind not in _RUN_KINDS:
        return None, ""
    argv = _normalize_check(check)
    if argv:
        return argv, ""
    received = "this call sent none" if check is None else "the supplied check holds no command"
    if check is not None and echo_check:
        received = f"check={repr(check)[:120]} holds no command"
    return None, (
        f"⚠️ TOOL_ARG_ERROR (verify_and_record): contract_kind={kind} requires `check`, and {received}. "
        'Send the command the host should run, e.g. check=["pytest","-q"] or check="pytest -q"; with no '
        "command to run use contract_kind=artifact_observation (artifact_paths) or "
        "no_visible_machine_contract. Nothing ran; no receipt was written."
    )


def _readonly_verification_refusal(ctx: ToolContext, kind: str) -> str:
    """The read-only exception is a typed zero-run receipt before leaf start."""
    if active_tool_profile(ctx) != "local_readonly_subagent":
        return ""
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if kind == "delegation_zero_run" and isinstance(bootstrap, dict) and not bool(bootstrap.get("physical_started")):
        return ""
    return (
        "⚠️ LOCAL_READONLY_SUBAGENT_BLOCKED: this profile may record only a "
        "delegation_zero_run receipt before its selected physical leaf starts."
    )


def _kept_claim_id(claim: str) -> str:
    """The claim a receipt is keyed by: a long one keeps a digest of the whole, so two that begin alike stay two."""
    return claim if len(claim) <= 120 else f"{claim[:103]}…{sha256_text(claim)[:16]}"


def _expected_operand_error(kind: str, match_mode: str, expected: Any) -> str:
    """Refuse before the run an expectation nothing can be compared with (BIBLE P6/P13): json_equals without a JSON
    value, exact_line without a line, explicit_metric without a metric. ``exact`` with an empty text is a claim (the
    check prints nothing) and ``substring`` with one is the exit-code-only check: both run."""
    if kind not in _RUN_KINDS:
        return ""
    text = str(expected or "").strip()
    if match_mode == "json_equals":
        try:
            json.loads(text)
        except ValueError:
            return ("⚠️ TOOL_ARG_ERROR (verify_and_record): expected_match=json_equals compares the output with the JSON "
                    "value in `expected`, and `expected` holds no JSON value. Nothing ran; no receipt was written.")
    if match_mode == "exact_line" and not text:
        return ("⚠️ TOOL_ARG_ERROR (verify_and_record): expected_match=exact_line needs the line to look for in "
                "`expected`. For an exit-code-only check leave expected_match out. Nothing ran; no receipt was written.")
    if kind != "explicit_metric" or match_mode == "bytes_equal" or text:
        return ""
    return (
        "⚠️ TOOL_ARG_ERROR (verify_and_record): contract_kind=explicit_metric requires a non-empty `expected` "
        "metric string (or expected_match=bytes_equal with artifact_paths=[a, b]). For an exit-code-only check "
        "use contract_kind=explicit_command. Nothing ran; no receipt was written."
    )


def verify_command_argument_error(ctx: ToolContext, args: dict[str, Any]) -> str:
    kind = normalize_verification_kind(args.get("contract_kind"))
    if kind not in _CONTRACT_KINDS:
        return ("⚠️ TOOL_ARG_ERROR (verify_and_record): "
                f"contract_kind must be one of {', '.join(_CONTRACT_KINDS)}.")
    # A forbidden kind needs neither command preparation nor a Safety assessment.
    if refusal := _readonly_verification_refusal(ctx, kind):
        return refusal
    # Before Settings selection, caller text that would need masking cannot be echoed.
    echo = not (args.get("env_from_settings") or args.get(SETTINGS_FILE_FIELD))
    if error := _verification_command(kind, args.get("check"), echo_check=echo)[1]:
        return error
    match_mode = str(args.get("expected_match") or "substring").strip().lower() or "substring"
    return _expected_operand_error(kind, match_mode, args.get("expected"))


def _json_strict_equal(left: Any, right: Any) -> bool:
    """Iterative JSON structural equality where booleans never alias ints/floats (True != 1, False != 0)."""
    stack = [(left, right)]
    while stack:
        a, b = stack.pop()
        if isinstance(a, bool) or isinstance(b, bool):
            if type(a) is not type(b) or a != b:
                return False
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if a != b:
                return False
        elif type(a) is not type(b):
            return False
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                return False
            for k in a:
                stack.append((a[k], b[k]))
        elif isinstance(a, list):
            if len(a) != len(b):
                return False
            stack.extend(zip(a, b))
        elif a != b:
            return False
    return True


def _expected_matches(out: str, expected: str, mode: str) -> bool:
    """Match `expected` against the check `out` under the declared `mode`. Substring
    (default) preserves legacy behavior; exact/exact_line/json_equals are opt-in
    stricter checks for tasks with a worked example or a structured deliverable."""
    if mode == "exact":
        return out.strip() == expected.strip()
    if mode == "exact_line":
        target = expected.strip()
        return any(line.strip() == target for line in out.splitlines())
    if mode == "json_equals":
        try:
            return _json_strict_equal(json.loads(out), json.loads(expected))
        except (ValueError, TypeError):
            return False
    return expected in out  # substring


# Check→argv normalization is the SSOT `shell_parse.normalize_check_argv` (shared with the
# shell guard so the guard inspects EXACTLY what executes; stringified-argv recovery + non-
# login `sh -c` PATH parity with run_command live there).
_normalize_check = normalize_check_argv

# Shell stages that, as the LAST stage of a pipeline, almost always exit 0 even when an earlier
# real command failed — so the pipeline's exit (POSIX: the last stage's) MASKS the true result.
_EXIT_MASK_FILTER_CMDS = frozenset({"tail", "head", "grep", "egrep", "fgrep", "sed", "awk", "cat", "tee", "tr", "sort", "uniq", "wc", "true", ":"})


def _check_has_exit_masking(argv: List[str]) -> tuple[bool, list[str]]:
    """Exit-code MASKING sensor (v6.52.2, FLAG-ONLY — never changes the verdict). Detects, in a
    SHELL-STRING check `["sh"/"bash"/..., "-c", text]`, constructs that launder the real exit code
    so a failing runner reads as exit 0 (the false-green tutanota hit): a trailing pipe into a text
    filter (`... | tail/head/grep/...`; POSIX pipeline exit = the LAST stage), `|| true` / `|| :`,
    or an explicit successful tail. Token-scans via shlex OUTSIDE quotes so a quoted
    literal (e.g. grep PATTERN '| tail') is not flagged. Mirrors the artifact_lifecycle flag: it
    informs the advisory reviewer + the agent, P5-clean (it decides nothing). It reads the command's
    text, not its run: ``pipefail`` or a later command may have let the failure through. Returns (masked, reasons)."""
    if not argv or len(argv) < 3:
        return False, []
    if pathlib.PurePath(str(argv[0])).name.lower() not in POSIX_SHELL_HEADS or str(argv[1]) not in ("-c", "-lc"):
        return False, []
    typed = shell_tokens_typed(str(argv[2]))
    if typed is None:
        return False, []
    # Strip only syntactic grouping, including punctuation glued to a pipe
    # (``)|(``). Quoted/escaped parentheses and operators remain literal data.
    toks: list[tuple[str, bool]] = []
    for token, operator in typed:
        if operator:
            toks.extend((part, True) for part in token.replace("(", " ").replace(")", " ").split())
        else:
            toks.append((token, False))
    reasons: list[str] = []
    for i, tok in enumerate(toks[:-1]):
        if tok == ("||", True) and toks[i + 1] in (("true", False), (":", False)):
            reasons.append("|| true")
            break
    pipe_positions = [i for i, tok in enumerate(toks) if tok == ("|", True)]
    if pipe_positions:
        nxt = pipe_positions[-1] + 1
        last_stage = pathlib.PurePath(toks[nxt][0]).name.lower() if nxt < len(toks) and not toks[nxt][1] else ""
        if last_stage in _EXIT_MASK_FILTER_CMDS:
            reasons.append(f"pipeline_{last_stage}")
    if len(toks) >= 2 and toks[-1] in (("true", False), (":", False)) and toks[-2] == (";", True):
        reasons.append("; true")
    if len(toks) >= 3 and toks[-2:] == [("exit", False), ("0", False)] and toks[-3] in ((";", True), ("||", True)):
        reasons.append("exit 0")
    seen: set = set()
    ordered = [r for r in reasons if not (r in seen or seen.add(r))]
    return bool(ordered), ordered


# Public name for the SECOND consumer: run_command/run_script read the same
# sensor to disclose a masked green in their result envelope: on an exit-0 result
# they append one EXIT_MASKING_NOTE and publish `exit_masking_reasons` in the
# result meta; status and exit code are unchanged and no receipt is written.
check_exit_masking = _check_has_exit_masking


def exit_masking_note(reasons: List[str]) -> str:
    """What a run tool and ``verify_and_record`` say, at call time, beside an exit 0 whose command text can hide a
    failure: the shape of that text (a category: ``|| :`` counts as ``|| true``) and what was not recorded, never
    what the run did."""
    found = ", ".join(f"a pipe into {name}" if (name := reason.removeprefix("pipeline_")) != reason else
                      f"{reason} or its like" for reason in reasons)
    return (f"EXIT_MASKING_NOTE: exit_code=0, and the command has a shape that can hide an earlier failure ({found}). "
            "The exits of its individual stages were not recorded: if they matter, run it without that part.")


_OBSERVABLE_EXTRA_ROOTS = ("subagent_projects", "deliverables", "artifact_store", "task_drive")


def _within_readonly_orchestrator_root(ctx: ToolContext, candidate: pathlib.Path) -> bool:
    """True when ``candidate`` resolves inside an observation-sanctioned resource
    root beyond the active workspace: the read-only orchestrator roots
    (``subagent_projects`` = the durable genesis/coop projects tree,
    ``deliverables`` = the unnamed-deliverables container) plus — derived from the
    ONE ``_POLICY`` matrix, not a private list (wave3 r24: verify refused the very
    ``artifact_store`` path the agent had just registered, forcing a Deliverables
    copy-shuffle) — the task's own ``artifact_store``/``task_drive``. Each root
    counts ONLY when the active profile can already read it per the matrix
    (``profile_readable_root_paths``), so this widens observation to nothing the
    profile cannot already ``read_file``. DISCLOSED NARROWING (capability delta,
    v6.91 scope S2): the pre-matrix version trusted ``subagent_projects``/
    ``deliverables`` UNCONDITIONALLY for every profile; the matrix drops them for
    profiles carrying no read verb on those roots — ``acting_subagent``,
    ``local_readonly_subagent``, ``skill_repair`` — so a child observing a
    sibling's coop-tree deliverable now falls through to the user_files guards
    (the projects tree overlaps the soft-protected workspace parent) and records
    REFUSED_OUT_OF_SCOPE where it previously recorded OBSERVED. Accepted: the
    refusal is a non-failure policy receipt, and sibling-deliverable observation
    rides the ORCHESTRATING parent (workspace_task / external_workspace_task /
    self_modification / operator_control keep the verbs), not the child.
    Deliberately NOT widened to
    ``system_repo``/``runtime_data``: existence-observation of the control plane
    stays out of scope (anti-cheat boundary). An existence/size observation only,
    never a content read."""
    from ouroboros.tool_access import path_is_relative_to, profile_readable_root_paths

    for label, root in profile_readable_root_paths(ctx):
        if label not in _OBSERVABLE_EXTRA_ROOTS:
            continue
        if candidate == root or path_is_relative_to(candidate, root):
            return True
    return False


def _confine_artifact_path(ctx: ToolContext, raw: str, *, cwd: pathlib.Path | None = None) -> tuple[pathlib.Path | None, str]:
    """SSOT confinement for a declared artifact path. The RESOLVED path (absolute or relative) must stay inside the active
    workspace, OR a read-only orchestrator root (subagent_projects / deliverables — existence observation of a child's
    deliverable), else clear the user_files guards (control-plane/secret and outside-home refused) — so a relative
    `../../etc/passwd` cannot probe arbitrary host files. Returns (candidate, refused_reason): the resolved host path, and
    a non-empty reason when refused; both falsy only for the empty string, because whitespace is part of a name."""
    from ouroboros.tool_access import path_is_relative_to, user_files_path_block_reason
    from ouroboros.tool_access_roots import RoomFolderUnavailable

    text = str(raw or "")
    if not text:
        return None, ""
    p = pathlib.Path(text)
    try:
        active = pathlib.Path(active_repo_dir_for(ctx)).resolve(strict=False)
    except RoomFolderUnavailable as exc:
        if cwd is None and not p.is_absolute():
            return None, f"relative artifact path needs an available project folder: {exc}"
        active = None
    candidate = (p if p.is_absolute() else (cwd or active) / p).resolve(strict=False)
    within_active = active is not None and path_is_relative_to(candidate, active)
    if within_active or _within_readonly_orchestrator_root(ctx, candidate):
        return candidate, ""
    if user_files_path_block_reason(ctx, candidate):
        # Prose for the call's result text: `path_for_prose` keeps a POSIX byte name exact and encodable.
        return None, f"path refused (outside workspace / control-plane): {path_for_prose(text)}"
    return candidate, ""


def _observe_artifacts(ctx: ToolContext, artifact_paths: List[str]) -> tuple[str, str]:
    """Read-only existence observation for declared deliverable paths. Never reads content.
    Returns (status, detail) where status is one of: ``observed`` (all present),
    ``fail`` (given but some missing / none given), or ``refused_out_of_scope`` (a path was
    refused by the confinement policy — a POLICY block, NOT a verification failure: it does
    not raise has_failures and is not a red FAIL in the UI, v6.57.0)."""
    missing: List[str] = []
    seen: List[str] = []
    for raw in artifact_paths:
        candidate, refused = _confine_artifact_path(ctx, raw)
        if refused:
            return "refused_out_of_scope", refused
        if candidate is not None:
            name = path_for_prose(str(raw))  # the same prose rule, for the spelling that was looked up
            seen.append(name)
            if not candidate.exists():  # a relative name resolves under the active workspace: say where the host looked
                missing.append(name if pathlib.Path(raw).is_absolute()
                               else f"{name} (resolved as {path_for_prose(str(candidate))})")
    if not seen:
        return "fail", "no artifact_paths given"
    if missing:
        return "fail", f"missing: {', '.join(missing[:10])}"
    return "observed", f"observed {len(seen)} artifact(s): {', '.join(seen[:10])}"


def _bytes_equal_confinement_block(
    ctx: ToolContext, a_raw: str, b_raw: str, *, work_dir: pathlib.Path, use_executor: bool
) -> str:
    """Confinement for the bytes_equal operands (adversarial r1 — the comparison is a
    BYTE-READ oracle: sizes + a hexdump of the first divergence). Both declared paths
    must clear the SAME boundaries every other artifact-path surface enforces:
    - `_confine_artifact_path` (workspace / read-only orchestrator roots / user_files
      guard — no control-plane, secret-shaped, or arbitrary-host reads);
    - the protected-artifacts policy for `read_bytes` (a black-box reference binary
      must not be byte-compared — that IS reading its bytes);
    - in-executor: workspace-RELATIVE paths only (no absolute / `..` — same rule as
      `_probe_artifact_lifecycle`, else cmp becomes an oracle over hidden grader files).
    DELIBERATE user_files lane (claudexor final review, declined-as-blocker): an
    in-home, non-secret, non-control-plane file that clears the user_files guard IS
    comparable — every profile that reaches this tool already holds full user_files
    READ (a size+hexdump is strictly weaker than the read_file it already has), and
    bench adapters jail user_files via OUROBOROS_USER_FILES_ROOT so hidden graders
    outside the jail still refuse. Returns a refusal string, or "" when both
    operands are comparable."""
    for raw in (a_raw, b_raw):
        if use_executor:
            _ep = pathlib.PurePosixPath(str(raw).replace("\\", "/"))
            if _ep.is_absolute() or ".." in _ep.parts:
                return f"bytes_equal refused: executor paths must be workspace-relative (got {raw!r})"
        candidate, refused = _confine_artifact_path(ctx, raw, cwd=work_dir)
        if refused:
            return f"bytes_equal refused: {refused}"
        if candidate is not None:
            try:
                from ouroboros.protected_artifacts import block_reason_for_path

                block = block_reason_for_path(ctx, candidate, "read_bytes")
            except Exception:
                block = ""
            if block:
                return f"bytes_equal refused: {block}"
    return ""


class _ByteComparison(NamedTuple):
    matched: bool | None
    detail: str
    cause: ComparisonCause | None = None


def _compare_files_bytes_equal(
    ctx: ToolContext, artifact_paths: List[str], work_dir: pathlib.Path, *, use_executor: bool
) -> _ByteComparison:
    """v6.60.0 expected_match="bytes_equal": byte-for-byte comparison of exactly TWO
    files (artifact_paths[0] vs [1]) — the golden-file/migration-parity shape a weaker
    substring check silently under-verifies. Runs on the SAME surface as the check
    (executor `cmp` in-container when the cwd is executor-mapped, host chunked read
    otherwise). Both operands are CONFINED first (see _bytes_equal_confinement_block) and reach both
    surfaces exactly as declared — a name's edge whitespace belongs to it, so no trimmed sibling is
    ever compared behind it (the receipt attests the name that was asked for).
    The detail can carry a bounded first-divergence hexdump. ``matched=None`` is
    no byte verdict: neither equality nor divergence. Where the executor attests
    why (start refusal, cmp timeout or unconfirmed backend completion), ``cause``
    records that separately from the primary command's process facts."""
    a_raw, b_raw = artifact_paths
    a_name, b_name = path_for_prose(a_raw), path_for_prose(b_raw)
    refusal = _bytes_equal_confinement_block(ctx, a_raw, b_raw, work_dir=work_dir, use_executor=use_executor)
    if refusal:
        return _ByteComparison(None, refusal)
    if use_executor:
        from ouroboros.workspace_executor import execute as _executor_execute

        try:
            res = _executor_execute(ctx, ["cmp", "--", a_raw, b_raw], pathlib.Path(work_dir), VERIFICATION_CMP_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:  # the check itself ended; only its comparison ran out of time
            return _ByteComparison(None, f"bytes_equal: executor cmp did not finish within {VERIFICATION_CMP_TIMEOUT_SEC}s", "timeout")
        except Exception as refused:  # only a typed start refusal is no verdict; Stop or Panic, Pause, the store propagate
            from ouroboros.owner_pause import OwnerPauseRefused
            from ouroboros.store import StoreError

            if (getattr(refused, "process_not_started", False) is not True
                    or isinstance(refused, (CommandAdmissionClosed, OwnerPauseRefused, StoreError))):
                raise
            return _ByteComparison(None, "bytes_equal: executor cmp was not started", "not_started")
        # Docker may have only its CLI's exit code, not completion of backend cmp.
        if getattr(res, "operation_outcome", None) == "unknown":
            return _ByteComparison(None, "bytes_equal: executor cmp completion was not confirmed", "unconfirmed")
        # No `or` coercion on an exit code: `None or 0` would read an unknown
        # outcome as cmp's success and report the two files byte-equal. Absent or
        # non-numeric is unknown, which is not equality.
        try:
            rc = int(getattr(res, "returncode", None))
        except (TypeError, ValueError):
            return _ByteComparison(None, f"bytes_equal: executor cmp returned no exit status for {a_name} vs {b_name}")
        # only this diagnostic note can be lost to a mask that cannot complete; the cmp exit and verdict below cannot
        out = masked_process_or_withheld((res.stdout or "", res.stderr or "")).strip()  # each stream masked on its own
        if rc == 0:
            return _ByteComparison(True, f"bytes_equal: {a_name} == {b_name} (executor cmp)")
        if rc != 1:
            # cmp semantics: 0=equal, 1=differ, >1=trouble (missing file, missing cmp
            # binary =127; a signal-killed cmp is no verdict either). Still a FAIL, but the
            # receipt names the INFRA cause instead of misattributing a tooling absence as
            # byte divergence (triad r3).
            return _ByteComparison(
                None,
                f"bytes_equal infra error (cmp exit {rc}, not a byte verdict) "
                f"({a_name} vs {b_name}): {out[:400] or 'no output'}",
            )
        return _ByteComparison(False, f"bytes differ ({a_name} vs {b_name}): {out[:400] or 'cmp exit ' + str(rc)}")

    def _resolve(text: str) -> pathlib.Path:
        p = pathlib.Path(text)
        return (p if p.is_absolute() else pathlib.Path(work_dir) / text).resolve(strict=False)

    a_path, b_path = _resolve(a_raw), _resolve(b_raw)
    for label, path in ((a_name, a_path), (b_name, b_path)):
        if not path.is_file():
            return _ByteComparison(None, f"bytes_equal: file not found: {label}")
    a_size, b_size = a_path.stat().st_size, b_path.stat().st_size
    offset = 0
    first_diff = -1
    with a_path.open("rb") as fa, b_path.open("rb") as fb:
        while True:
            ca, cb = fa.read(65536), fb.read(65536)
            if not ca and not cb:
                break
            if ca != cb:
                limit = min(len(ca), len(cb))
                for i in range(limit):
                    if ca[i] != cb[i]:
                        first_diff = offset + i
                        break
                if first_diff < 0:
                    first_diff = offset + limit  # one file is a prefix of the other
                break
            offset += len(ca)
    if first_diff < 0 and a_size == b_size:
        return _ByteComparison(True, f"bytes_equal: {a_name} == {b_name} ({a_size} bytes)")
    if first_diff < 0:
        first_diff = min(a_size, b_size)
    window_start = max(0, first_diff - 16)

    def _hexwin(path: pathlib.Path) -> str:
        try:
            with path.open("rb") as f:
                f.seek(window_start)
                return f.read(48).hex(" ")
        except OSError:
            return "(unreadable)"

    return _ByteComparison(
        False,
        f"bytes differ at offset {first_diff} (sizes {a_size} vs {b_size}).\n"
        f"{a_name} @{window_start}: {_hexwin(a_path)}\n"
        f"{b_name} @{window_start}: {_hexwin(b_path)}",
    )


def _probe_artifact_lifecycle(
    ctx: ToolContext, artifact_paths: List[str], work_dir: pathlib.Path, *, use_executor: bool
) -> tuple[list[dict], list[str]]:
    """C (after-only): for each agent-declared artifact path, record whether it still exists
    AFTER the run-kind check — probed via the SAME surface as the check (executor when the cwd
    is executor-mapped, else host). FLAG-ONLY structural fact: catches a check that built then
    DELETED the deliverable it just attested (e.g. compile+import+rm a `.so` → green self-check,
    red grade). HOST-INITIATED probe only (not the agent's declared check; never re-enters the
    safety gate, not itself attestable). Stop now skips the remaining executor probes without replacing
    the primary check or comparison outcome. Returns (artifact_lifecycle, artifacts_missing_after)."""
    lifecycle: list[dict] = []
    missing_after: list[str] = []
    surface = "executor" if use_executor else "host"
    stop = turn_stop_reader(ctx) if use_executor else None
    stopped = False
    for text in artifact_paths[:20]:
        exists: bool | None = None
        check_surface = surface
        try:
            if use_executor:
                # Probe IN the same container as the check, CONFINED to the check's workspace:
                # only a workspace-RELATIVE path (resolves under work_dir in-container) is probed.
                # An absolute or traversing path is NOT probed — else the flag could detect hidden
                # grader files (e.g. /hidden/tests), weakening the public-info-only anti-cheat boundary.
                _ep = pathlib.PurePosixPath(text.replace("\\", "/"))
                if stopped or _ep.is_absolute() or ".." in _ep.parts:
                    check_surface = "unavailable"
                elif stop is not None and stop() is True:
                    stopped, check_surface = True, "unavailable"
                else:
                    from ouroboros.workspace_executor import execute as _executor_execute
                    res = _executor_execute(ctx, ["sh", "-c", 'test -e "$1"', "_", text], pathlib.Path(work_dir), 30, stop=stop)
                    rc = res.returncode
                    if res.operation_outcome == "completed" and type(rc) is int and rc in (0, 1):
                        exists = rc == 0
                    else:  # a Docker CLI exit or a failed probe is not an observation of the file
                        check_surface = "unavailable"
            else:
                # HOST branch: resolve a RELATIVE path against the CHECK's cwd (work_dir) — the
                # check ran there, so its relative deliverable lives there. A relative path MUST
                # stay inside work_dir: a `../` traversal escaping it is NOT probed. This is a
                # string-shape confinement (resolve-then-contain), so it holds regardless of where
                # work_dir sits — a temp work_dir nested under $HOME (Windows runners) cannot be
                # escaped into the home tree. An ABSOLUTE path is probed only if it clears the
                # user_files guard (control-plane/secret/outside-home); else it is not probed.
                from ouroboros.tool_access import path_is_relative_to, user_files_path_block_reason

                raw_p = pathlib.Path(text)
                wd = pathlib.Path(work_dir).resolve(strict=False)
                if raw_p.is_absolute():
                    candidate = raw_p.resolve(strict=False)
                    if user_files_path_block_reason(ctx, candidate):
                        check_surface = "unavailable"
                    else:
                        exists = bool(candidate.exists())
                else:
                    candidate = (wd / text).resolve(strict=False)
                    if candidate == wd or path_is_relative_to(candidate, wd):
                        exists = bool(candidate.exists())
                    else:
                        check_surface = "unavailable"
        except CommandStopped:
            stopped, check_surface = True, "unavailable"
        except Exception:  # noqa: BLE001 — probe is advisory; never break the receipt
            exists, check_surface = None, "unavailable"
        lifecycle.append({"path": text, "exists_after": exists, "check_surface": check_surface})
        if exists is False:
            missing_after.append(text)
    return lifecycle, missing_after


def _record_delegation_zero_run(
    ctx: ToolContext,
    *,
    bootstrap: dict[str, Any],
    task_id: str,
    criterion_id: str,
    criterion_basis: Any,
    check: Any,
    kwargs: dict[str, Any],
) -> str:
    """Record one actor-first no-physical-run decision after custody is clear."""

    if bool(bootstrap.get("physical_started")):
        return (
            "⚠️ TOOL_ARG_ERROR (verify_and_record): delegation_zero_run is no longer "
            "available after the selected physical leaf has started."
        )
    if bool(bootstrap.get("zero_run_receipt_recorded")):
        return (
            "⚠️ TOOL_ARG_ERROR (verify_and_record): delegation_zero_run already "
            "has a durable terminal decision for this actor."
        )
    decision = str(
        kwargs.get("zero_run_decision") or kwargs.get("decision") or ""
    ).strip().lower()
    if decision not in _ZERO_RUN_DECISIONS:
        return (
            f"⚠️ TOOL_ARG_ERROR (verify_and_record): zero_run_decision={decision!r} must be one of "
            f"{', '.join(_ZERO_RUN_DECISIONS)}."
        )
    basis = " ".join(str(
        kwargs.get("zero_run_basis")
        or kwargs.get("reason")
        or criterion_basis
        or check
        or ""
    ).split()).strip()
    if not basis:
        return (
            "⚠️ TOOL_ARG_ERROR (verify_and_record): delegation_zero_run requires a "
            "non-empty zero_run_basis explaining the host-visible evidence or blocker."
        )
    receipt: dict[str, Any] = {
        "tool": "verify_and_record",
        "contract_kind": "delegation_zero_run",
        "status": "declared",
        "zero_run": True,
        "zero_run_decision": decision,
        "zero_run_basis": _bounded(basis, _RECEIPT_DECLARED_SUMMARY_CAP),
        "physical_run_started": False,
        "route": str(bootstrap.get("route_id") or ""),
        "work_order_fingerprint": str(bootstrap.get("work_order_fingerprint") or ""),
        "ts": utc_now_iso(),
    }
    if crit := str(criterion_id or "").strip():
        receipt["criterion_id"] = _kept_claim_id(crit)
    try:
        from ouroboros import delegate_custody as custody
        from ouroboros.delegate_recovery import unsettled_start_ids
        from ouroboros.subagent_bootstrap import _durable_zero_run_receipt

        drive_root = custody.custody_root(ctx)
        with custody.actor_decision_lock(drive_root, task_id):
            if custody.custody_log_unreadable(drive_root):
                return (
                    "⚠️ TOOL_ERROR (verify_and_record): zero_run_custody_unknown: "
                    "the custody event log exists but cannot be read, so the host "
                    "cannot prove that no physical start/run remains; no zero-run "
                    "receipt was written (custody_log_unreadable)."
                )
            gaps: set[str] = set()
            prior = _durable_zero_run_receipt(ctx, gap_reasons=gaps)
            if prior:
                return (
                    "⚠️ TOOL_ARG_ERROR (verify_and_record): delegation_zero_run already "
                    "has a durable terminal decision for this actor."
                )
            blockers = unsettled_start_ids(drive_root, task_id)
            if any(blockers.values()):
                return (
                    "⚠️ TOOL_ERROR (verify_and_record): zero_run_requires_settlement: "
                    "this task has an open run, ambiguous start invocation, or "
                    "undisposed physical result. blockers="
                    + json.dumps(blockers, ensure_ascii=False, sort_keys=True)
                )
            if gaps:
                # Empty physical custody is the authority needed to re-ground a
                # damaged zero-run stream.  Preserve the evidence gap on the new
                # typed receipt instead of turning recovery into a self-deadlock.
                receipt["regrounds_zero_run_authority"] = True
                receipt["prior_zero_run_evidence_gaps"] = sorted(gaps)
            # A zero-run is lifecycle authority for the actor, so keep it on the
            # canonical budget root rather than an ephemeral child drive.
            written = append_verification_receipt(
                canonical_data_root(ctx), task_id, receipt,
            )
            # Lost append confirmation does not erase an exact row the same recovery
            # reader can already see. Settle the actor's projection under the lock,
            # but keep the reply about this append unconfirmed.
            if written or _durable_zero_run_receipt(ctx, gap_reasons=set()) == receipt:
                bootstrap.update(zero_run_decision=decision, zero_run_basis=receipt["zero_run_basis"],
                                 zero_run_receipt_recorded=True, exact_start_pending=False)
                bootstrap.pop("zero_run_evidence_status", None)
                bootstrap.pop("zero_run_evidence_gaps", None)
    except Exception as exc:
        return (
            "⚠️ TOOL_ERROR (verify_and_record): zero_run_custody_unknown: "
            "the host could not confirm the atomic claim of a zero-run decision "
            f"({type(exc).__name__}: {exc}). Check custody and the receipt log before repeating it."
        )
    if not written:
        return (
            "⚠️ TOOL_ERROR (verify_and_record): the delegation_zero_run receipt "
            "write was not confirmed. Check the receipt log before repeating the decision."
        )
    return (
        "verify_and_record [delegation_zero_run] "
        f"{decision.upper()}: no physical leaf was started; typed host receipt recorded."
    )


def _format_run_reply(
    *,
    kind: str,
    passed: bool,
    rc: int,
    match_mode: str,
    expected_s: str,
    binding: ResolvedResourceBinding,
    receipt: dict[str, Any],
    missing_after: list[str],
    masked: bool,
    mask_reasons: list[str],
    shown: str,
) -> str:
    """Format the live tool reply for a completed run-kind verify_and_record check."""
    src_note = _criterion_source_note(receipt)
    missing_note = f"; absent after check: {', '.join(missing_after)}" if missing_after else ""
    mask_note = f"\n\n{exit_masking_note(mask_reasons)}" if masked and rc == 0 else ""
    if passed:
        cmp_fact = (
            "files_equal=true" if match_mode == "bytes_equal"
            else f"matched={expected_s!r} ({match_mode})" if expected_s or match_mode == "exact"
            else "no output comparison"
        )
        header = (
            f"verify_and_record [{kind}] recorded: exit={rc} ({cmp_fact}); "
            f"root={binding.root}, cwd={binding.target_path}{src_note}{missing_note}. Receipt recorded."
        )
    else:
        exp_note = (f" expected={expected_s!r} ({match_mode})" if expected_s else "" if match_mode != "exact" else
                    " expected no output (exact; for an exit-code-only check leave expected_match out)")
        header = (
            f"verify_and_record [{kind}] FAIL: exit={rc}{exp_note}; "
            f"root={binding.root}, cwd={binding.target_path}{src_note}{missing_note}. Receipt recorded."
        )
    return f"{header}\n\n{shown}{mask_note}"


def _record_inconclusive_check(ctx, receipt, argv, binding, why, output, facts) -> str:
    """One receipt for a primary check without a verdict, with the same argv identity as a confirmed run."""
    summary, shown, retention = check_output_views(ctx, output, captured=True)
    receipt.update(status="fail", returncode=None, matched=None, check=shlex.join(argv),
                   check_rendering=CHECK_RENDERING_SHLEX_JOIN, summary=f"{why}\n{summary}", **retention)
    receipt.update({k: v for k, v in facts.items() if k in _RECEIPT_PROCESS_KEYS})
    kind = receipt["contract_kind"]
    header = (f"verify_and_record [{kind}] FAIL: {why}. "
              f"root={binding.root}, cwd={binding.target_path}{_criterion_source_note(receipt)}. Receipt recorded.")
    return _record_run_check(ctx, receipt, f"{header}\n\n{shown}", compared=False,
                             detail=receipt["summary"], observed=why, shown=shown)


@process_environment_tool
def _verify_and_record(
    ctx: ToolContext,
    contract_kind: str = "",
    criterion_id: str = "",
    check: Any = None,
    expected: str = "",
    cwd: str = "",
    _resolved_binding: ResolvedResourceBinding | None = None,
    **kwargs,
) -> str:
    expected_match = kwargs.get("expected_match", "substring")
    # Only the empty string names nothing; spaces are part of the operand.
    raw_paths = kwargs.get("artifact_paths")
    artifact_paths = [p for p in raw_paths if isinstance(p, str) and p] if isinstance(raw_paths, (list, tuple)) else []
    criterion_source = kwargs.get("criterion_source", "")
    criterion_basis = kwargs.get("criterion_basis", "")
    bucket = str(kwargs.get("bucket") or "")
    skill_name = str(kwargs.get("skill_name") or "")
    kind = normalize_verification_kind(contract_kind)
    if kind not in _CONTRACT_KINDS:
        return f"⚠️ TOOL_ARG_ERROR (verify_and_record): contract_kind={kind!r} must be one of {', '.join(_CONTRACT_KINDS)}."
    # Keep this check for direct callers as well as registry dispatch.
    if refusal := _readonly_verification_refusal(ctx, kind):
        return refusal
    match_mode = str(expected_match or "substring").strip().lower() or "substring"
    if match_mode not in _EXPECTED_MATCH_KINDS:
        return f"⚠️ TOOL_ARG_ERROR (verify_and_record): expected_match={match_mode!r} must be one of {', '.join(_EXPECTED_MATCH_KINDS)}."
    if match_mode == "bytes_equal" and kind not in _RUN_KINDS:
        # Silently accepting-and-ignoring the comparison would fake a stronger
        # verification than actually ran (adversarial r1 soft finding).
        return (
            "⚠️ TOOL_ARG_ERROR (verify_and_record): expected_match=bytes_equal only applies to "
            f"run-kind checks ({', '.join(_RUN_KINDS)}) — with contract_kind={kind} no comparison "
            "would run. Use a run kind (check may be as simple as ['true'])."
        )
    if match_mode == "bytes_equal" and str(expected or "").strip():
        # Receipt honesty (scope r6): `expected` is never consulted in bytes_equal
        # mode — recording it beside matched=true would read as a checked substring.
        return (
            "⚠️ TOOL_ARG_ERROR (verify_and_record): expected_match=bytes_equal takes NO `expected` "
            "string — the verdict is the byte-parity of artifact_paths=[a, b]. Drop `expected`, "
            "or use a substring/exact mode to match output text."
        )
    task_id = str(getattr(ctx, "task_id", "") or "")
    drive_root = getattr(ctx, "drive_root", None)
    expected_s = str(expected or "").strip()
    if metric_error := _expected_operand_error(kind, match_mode, expected_s):
        return metric_error
    if kind == "delegation_zero_run":
        # This is a typed actor-first disclosure, not a general-purpose way to
        # relabel an ordinary task.  The private bootstrap marker is created by
        # the host before the first model episode and is intentionally the only
        # authority that can mint this receipt.
        bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
        if not isinstance(bootstrap, dict):
            return (
                "⚠️ TOOL_ARG_ERROR (verify_and_record): delegation_zero_run is only "
                "available to a configured actor-first session."
            )
        return _record_delegation_zero_run(
            ctx,
            bootstrap=bootstrap,
            task_id=task_id,
            criterion_id=criterion_id,
            criterion_basis=criterion_basis,
            check=check,
            kwargs=kwargs,
        )
    receipt: dict[str, Any] = {"tool": "verify_and_record", "contract_kind": kind, "expected": expected_s, "expected_match": match_mode, "ts": utc_now_iso()}
    crit = str(criterion_id or "").strip()
    if crit:
        receipt["criterion_id"] = _kept_claim_id(crit)
    # v6.54.4 criterion provenance (FLAG-ONLY, status never changes): where did
    # this success criterion come from — stated by the task, or synthesized by
    # the agent? agent_defined receipts surface to the acceptance reviewer and
    # in the record (the call's own result says it when the check runs).
    # Default agent_defined: an UNDECLARED provenance must not read as task-stated.
    _source = str(criterion_source or "").strip().lower()
    receipt["criterion_source"] = _source if _source in ("task_stated", "agent_defined") else "agent_defined"
    _basis = " ".join(str(criterion_basis or "").split()).strip()
    if _basis:
        receipt["criterion_basis"] = _basis[:500]

    argv, command_error = _verification_command(kind, check)
    if command_error:
        return command_error
    if argv:
        if match_mode == "bytes_equal" and len(artifact_paths) != 2:
            return (
                "⚠️ TOOL_ARG_ERROR (verify_and_record): expected_match=bytes_equal requires "
                "artifact_paths=[<file_a>, <file_b>] — exactly two files to compare byte-for-byte "
                "after the check runs."
            )
        if match_mode == "bytes_equal":  # stated before the run: a check cut short keeps what it was going to compare
            receipt["compared_paths"] = sorted(artifact_paths)
        from ouroboros.tools.shell import (
            _executor_can_run_cwd,
            _shell_env_for_cwd,
            _tracked_subprocess_run,
        )
        from ouroboros.workspace_executor import execute as executor_execute

        if refusal := command_start_refusal(ctx, "verify_and_record", kwargs.get("timeout_sec")):
            return refusal
        try:
            binding = _resolved_binding if _resolved_binding is not None else build_resolved_resource_binding(
                ctx,
                operation="shell",
                process_cwd=cwd,
                bucket=bucket,
                skill_name=skill_name,
            )
            work_dir = pathlib.Path(binding.target_path)
        except (OSError, ValueError) as exc:
            return f"⚠️ VERIFY_CWD_BLOCKED: check cwd escapes allowed roots: {exc}."
        receipt["resource_binding"] = {
            "root": binding.root,
            "base_path": str(binding.base_path),
            "target_path": str(binding.target_path),
            "source": binding.source,
            "skill_name": binding.skill_name,
        }
        bootstrap_process_path()  # mirror run_command: ensure the check sees the full PATH
        use_executor = _executor_can_run_cwd(ctx, pathlib.Path(work_dir))
        # R4: the node resolver never rewrites args["check"] — the ORIGINAL argv
        # stays the receipt's identity below — so the resolver-chosen runtime
        # (bundled node when the PATH candidate is missing/probe-dead) reaches
        # execution through the per-call attestation instead. The emergency
        # PATH prepend rides the same attestation; both are None/no-op on every
        # healthy path, keeping argv, env, and receipts byte-identical.
        node_resolution = active_node_resolution(ctx)
        exec_argv = list(argv)
        if (
            node_resolution is not None
            and node_resolution.changed
            and exec_argv
            and exec_argv[0] == node_resolution.requested_interpreter
        ):
            exec_argv[0] = node_resolution.resolved_interpreter
        # D6 disclosure facts (stream B): how long the check's process lived,
        # and — when the resolver substituted the physical executable (the
        # registry bridges the stream-A attestation into
        # ``ctx._process_resolved_runtime``) — which runtime actually ran.
        # Disclosure ONLY: receipt identity/reconciliation (`check` text) is
        # untouched, and the agent-visible result text below is unchanged.
        _check_started_ts = time.monotonic()
        _resolved_runtime = active_resolved_runtime(ctx)
        from ouroboros.workspace_executor import overlay_env
        selected_env = selected_process_environment()
        run_env = apply_env_path_prepend(overlay_env(_shell_env_for_cwd(ctx, pathlib.Path(work_dir)), selected_env), node_resolution)
        record_runtime_selection(ctx, exec_argv, work_dir, run_env)
        # The one resolution the loop's outer wait also reads, so this check's own timeout fires first; read with
        # the bound after the preparation, beside the dispatch: a bound it spent starts no check.
        timeout = command_timeout_for_call("verify_and_record", kwargs, ctx)
        if refusal := command_start_refusal(ctx, "verify_and_record", kwargs.get("timeout_sec")):
            return refusal
        try:
            if use_executor:
                # Same host-owned executor backend + isolation as run_command (e.g. docker_exec
                # NetworkMode=none): the check runs where the agent's other commands run, not on the host.
                res = executor_execute(
                    ctx, exec_argv, pathlib.Path(work_dir), timeout,
                    env_overlay=interpreter_path_overlay(node_resolution),
                    stop=turn_stop_reader(ctx), memory=True,
                    **({"target_env": selected_env} if selected_env else {}),
                )
            else:
                res = _tracked_subprocess_run(
                    exec_argv, cwd=str(work_dir),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout,
                    stop=turn_stop_reader(ctx), memory=True,
                    **({"env": run_env} if run_env is not None else {}),
                )
        except (subprocess.TimeoutExpired, CommandStopped) as ended:
            # The check is a child of THIS call, so its interruption is published
            # on the typed process-facts channel exactly like run_command's, and the
            # receipt discloses the SAME published facts (one derivation).
            why, out, facts = _interrupted_check(ended, timeout, started_ts=_check_started_ts,
                                                 resolved_runtime=_resolved_runtime)
            return _record_inconclusive_check(ctx, receipt, argv, binding, why, out, facts)
        except Exception as refused:  # refused before any argv ran: no verdict, no receipt; anything else propagates
            return start_refused_result(ctx, refused, tool="verify_and_record", where=f"root={binding.root}, cwd={binding.target_path}", started_ts=_check_started_ts)
        if use_executor and res.operation_outcome == "unknown":
            # The launcher returned, but the executor did not confirm the check's exit.
            # Neither output matching nor post-check file observations can attest this run.
            receipt["check_unconfirmed"] = True
            why = "the executor did not confirm that the check finished; nothing was compared"
            facts = publish_process_facts(started_ts=_check_started_ts, resolved_runtime=_resolved_runtime,
                                          memory_oom=getattr(res, "memory_oom", None))
            return _record_inconclusive_check(ctx, receipt, argv, binding, why, (res.stdout, res.stderr), facts)
        # Full output captured in-handler BEFORE any transport truncation.
        out = (res.stdout or "") + (("\n" + res.stderr) if res.stderr else "")
        rc = res.returncode
        # Same typed publication as the timeout branch: the check's own exit and (POSIX) signal,
        # measured here, not re-read from the ``exit=`` the result text renders for the agent.
        _facts = publish_process_facts(
            returncode=rc, started_ts=_check_started_ts,
            resolved_runtime=_resolved_runtime, memory_oom=getattr(res, "memory_oom", None),
        )
        if match_mode == "bytes_equal":
            # v6.60.0: after the check, the VERDICT is the byte-parity of the two
            # declared files (golden-file shape); the check's own exit still gates.
            matched, _cmp_detail, _cmp_cause = _compare_files_bytes_equal(
                ctx, artifact_paths, pathlib.Path(work_dir), use_executor=use_executor
            )
            if _cmp_cause is not None:
                receipt["comparison_cause"] = _cmp_cause
            _cmp_detail = masked_process_or_withheld(_cmp_detail, stream=False)  # one masked text for the metadata detail and the shown note
        else:
            matched = _expected_matches(out, expected_s, match_mode)
        passed = (rc == 0) and matched
        shown_summary, shown, retention = check_output_views(ctx, (res.stdout or "", res.stderr or ""))  # process output only
        if match_mode == "bytes_equal":  # the comparison message is shown and recorded beside it, in neither the summary nor the source
            receipt["comparison_detail"] = _cmp_note = _bounded(receipt_line_safe(_cmp_detail), 1000)
            shown = "\n\n".join(part for part in (shown, "[bytes_equal] " + _cmp_note) if part)
        compared = matched is not None if match_mode == "bytes_equal" else bool(expected_s) or match_mode == "exact"
        # `shlex.join`, never `" ".join` (v6.78.0): this text is the verification's
        # IDENTITY downstream (`_outcome_receipts.receipt_canonical_identity`), and a
        # space-join is not injective — argv `["echo","a b"]` and `["echo","a","b"]`
        # rendered identically, so a green on one could clear a red on the other.
        # `shlex.join` is the exact inverse of the lexer that identity re-tokenizes with
        # (`shell_parse.shell_tokens`), so the stored text round-trips back to this argv.
        # The rendering stamp makes old/new spellings incomparable: changing only
        # the renderer reopens the collision across versions.
        receipt.update({"status": "pass" if passed else "fail", "returncode": rc, "matched": bool(matched) if compared else None, "check": shlex.join(argv), "check_rendering": CHECK_RENDERING_SHLEX_JOIN, "summary": shown_summary, **retention})
        # D6/D7 disclosure keys (node-runtime sprint stream B), now copied from
        # the one publication above — see _RECEIPT_PROCESS_KEYS for which keys
        # and why. Disclosure-only: receipt IDENTITY (`check` text) and
        # reconciliation read none of them.
        receipt.update({k: v for k, v in _facts.items() if k in _RECEIPT_PROCESS_KEYS})
        # C: after-only artifact-lifecycle FLAG (status unchanged — flag-only). If the agent
        # declared artifact_paths, record whether each still exists after the check, probed via
        # the SAME surface as the check, so a build-then-delete is visible to the advisory reviewer.
        _missing_after: list[str] = []
        if artifact_paths:
            _lifecycle, _missing_after = _probe_artifact_lifecycle(ctx, artifact_paths, pathlib.Path(work_dir), use_executor=use_executor)
            if _lifecycle:
                receipt["artifact_lifecycle"] = _lifecycle
            if _missing_after:
                receipt["artifacts_missing_after"] = _missing_after
        # Exit-masking sensor (v6.52.2, FLAG-ONLY — status unchanged): record when the check's own
        # shell pipeline can launder the real exit code (e.g. `... | tail`, `|| true`). Surfaced to
        # the advisory reviewer and in this call's own result, so a PASS over a masked check is reconsidered.
        _masked, _mask_reasons = _check_has_exit_masking(argv)
        if _masked:
            receipt["check_exit_masking"] = True
            receipt["check_exit_masking_reasons"] = _mask_reasons
        reply = _format_run_reply(
            kind=kind, passed=passed, rc=rc, match_mode=match_mode, expected_s=expected_s,
            binding=binding, receipt=receipt, missing_after=_missing_after,
            masked=_masked, mask_reasons=_mask_reasons, shown=shown,
        )
        return _record_run_check(ctx, receipt, reply, compared=compared,
                                 detail=_cmp_detail if match_mode == "bytes_equal" else "",
                                 observed=f"verdict={'PASS' if passed else 'FAIL'}, exit={rc}", shown=shown)

    if kind == "artifact_observation":
        obs_status, detail = _observe_artifacts(ctx, artifact_paths)
        receipt.update({"status": obs_status, "paths": artifact_paths, "summary": detail})
        if not append_verification_receipt(drive_root, task_id, redact_process_data(receipt)):
            return _receipt_custody_failure(kind, f"{obs_status}: {detail}")
        # refused_out_of_scope is a POLICY block, not a verification failure — surface it honestly (not a red FAIL) so a
        # deliverable outside the observable roots doesn't force the agent to declare no_visible_machine_contract (v6.57.0).
        if obs_status == "refused_out_of_scope":
            return (
                "verify_and_record [artifact_observation] REFUSED_OUT_OF_SCOPE: "
                f"{detail}. Not a failure — the path is outside this profile's "
                "observable roots (the active workspace plus whichever of "
                "subagent_projects / deliverables / artifact_store / task_drive "
                "the active profile can read). Receipt recorded."
            )
        verdict = "OBSERVED" if obs_status == "observed" else "FAIL"
        text = f"verify_and_record [artifact_observation] {verdict}: {detail}{_criterion_source_note(receipt)}. Receipt recorded."
        return _publish_verification(ctx, text, receipt, compared=False, detail=detail) if obs_status == "fail" else text

    # no_visible_machine_contract: an honest escape hatch — no host run, the agent's
    # best proxy + residual risk is recorded as a receipt and judged by a reviewer.
    # The agent's own text, not a render of an argv that ran — its own rendering stamp.
    receipt.update({"status": "declared", "check": str(check or ""), "check_rendering": CHECK_RENDERING_DECLARED_TEXT, "summary": _bounded(expected_s or str(check or ""), _RECEIPT_DECLARED_SUMMARY_CAP)})
    if not append_verification_receipt(drive_root, task_id, redact_process_data(receipt)):
        return _receipt_custody_failure(kind, receipt["summary"])
    return (
        "verify_and_record [no_visible_machine_contract] DECLARED: no host-checkable contract; "
        "your stated proxy + residual risk recorded as a receipt for review."
    )


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry("verify_and_record", {
            "name": "verify_and_record",
            "description": (
                "Run a verification check or observe deliverable paths and record the observed result as a receipt. "
                "Run kinds (require check): visible_verifier/explicit_command (exit 0 plus any expected match), "
                "explicit_metric (requires expected unless expected_match='bytes_equal'). "
                "Other kinds: artifact_observation (confirms artifact_paths exist), "
                "no_visible_machine_contract (records your best proxy and risk for review when no machine check exists), "
                "delegation_zero_run (incomplete/unknown decision for configured session actors whose physical leaf never "
                "started; requires zero_run_decision + zero_run_basis). "
                "Verify against the task's own statement and materials, your human's words, installed oracles and your "
                "independent checks. A passing receipt attests only this check, not an outcome the check could have passed without."
            ),
            "parameters": {"type": "object", "properties": {
                "contract_kind": {"type": "string", "enum": list(_CONTRACT_KINDS), "description": "Declare how the deliverable is verifiable; the host never guesses."},
                "criterion_id": {"type": "string", "default": "", "description": "Supported claim id from task_contract.acceptance_claims, when present."},
                "criterion_source": {"type": "string", "enum": ["task_stated", "agent_defined"], "default": "agent_defined", "description": "task_stated: stated in task/instructions; agent_defined: synthesized by you. Flag only: double-check an agent_defined criterion matches the actual requirement."},
                "criterion_basis": {"type": "string", "default": "", "description": "Optional: which plausible failure this check or observation would tell apart from success, and what remains unchecked."},
                "zero_run_decision": {"type": "string", "enum": list(_ZERO_RUN_DECISIONS), "description": "delegation_zero_run only: actor's typed decision when no selected physical leaf started."},
                "zero_run_basis": {"type": "string", "description": "Required for delegation_zero_run: concise host-visible evidence/blocker, never inferred from final prose."},
                "check": {"description": "Command as argv (['pytest','-q']) or shell one-liner (required for run kinds).", "type": ["array", "string"], "items": {"type": "string"}},
                "expected": {"type": "string", "default": "", "description": "Expected output of run kinds (explicit_metric needs it unless bytes_equal); empty exact: none."},
                "expected_match": {"type": "string", "enum": list(_EXPECTED_MATCH_KINDS), "default": "substring", "description": "Compare expected as substring (default), exact stripped output, exact_line (any trimmed line equals expected), or json_equals (strict parsed JSON: bool != int, key-order agnostic). bytes_equal compares artifact_paths=[a,b] after check, records a bounded first-divergence hexdump for golden/migration parity, and takes no expected. Prefer strict matching for exact outputs and worked examples."},
                "artifact_paths": {"type": "array", "items": {"type": "string"}, "description": "artifact_observation checks existence/size only in active_workspace and this profile's readable roots (orchestrating parents can confirm subagent_projects/deliverables; child/readonly profiles lack these roots; outside returns non-fatal refused_out_of_scope). On run kinds, also checks cwd-relative paths still exist (advisory artifact_lifecycle identifies checks that deleted deliverables)."},
                "env_from_settings": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Run kinds: env var → saved setting key; existing Settings-selection authority and secret masking apply."},
                SETTINGS_FILE_FIELD: SETTINGS_FILE_TOOL_SCHEMA,
                "cwd": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "Run kinds: omit for active_workspace; system_repo[/subdir] for Ouroboros; "
                        "skill_payload[/subdir] with bucket+skill_name for a skill. "
                        "Docker backend aliases inside active_workspace are accepted."
                    ),
                },
                "bucket": {
                    "type": "string",
                    "enum": ["external", "clawhub", "ouroboroshub", "user_repo"],
                    "description": "Physical skill location for cwd=skill_payload[/subdir].",
                },
                "skill_name": {
                    "type": "string",
                    "description": "Exact skill identity for cwd=skill_payload[/subdir].",
                },
                "timeout_sec": {"type": "integer", "description": "Optional check timeout override; one this platform cannot wait on is refused."},
            }, "required": ["contract_kind"]},
        }, _verify_and_record, is_code_tool=True, timeout_sec=900, mutates_worktree=True),
    ]
