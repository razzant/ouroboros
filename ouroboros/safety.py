"""
Policy-based safety check for tool calls.

Built-ins carry an explicit policy (a ``TOOL_POLICY`` entry, else their own
``ToolEntry`` declaration); unknown tools default to one light-model check.
Structured resource admission precedes the assessment; review evidence and
actual execution remain independent of the Cyber advisory decision.
"""

from functools import partial
import json
import logging
import pathlib
import re
import time
from typing import Tuple, Dict, Any, List, Optional

from ouroboros.config import get_runtime_mode, get_safety_call_timeout_sec, get_safety_max_tokens, get_safety_mode
from ouroboros.model_slots import SafetySlotWatch, safety_route, safety_slot_watch
from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
from ouroboros.llm import LLMClient
from ouroboros.loop_llm_call import classify_llm_exception
from ouroboros.pricing import emit_llm_usage_event, normalize_usage_cost
from ouroboros.provider_models import provider_for_model
from ouroboros.utils import sanitize_tool_result_for_log, utc_now_iso
from ouroboros.config import SETTINGS_DEFAULTS, runtime_setting
from ouroboros.settings_integrity import runtime_catalog_settings
from ouroboros.deployment_policy import (
    RELEASE_AFTER_DANGEROUS, RELEASE_UNJUDGED, REPEAT_AFTER_DANGEROUS, checker, organization_rules, safety_exit_open,
)
from ouroboros.safety_config import OWNER_RULES_KEY, coverage_kind
from ouroboros.safety_evidence import (
    REPAIR_INSTRUCTION, _answered_nothing, _body_is_quota_refusal, _safety_attempt_binding, _safety_attempt_route,
    _safety_deadline_epoch, attach_quote_sources, call_subject, check_prompt, eligible_wake_reading,
    fit_addressed_wake, fit_check_prompt, held_document as _held_document, provider_size_refusal,
    resolve_safety_second_check, second_check_failure, unparsed_hold,
)
from ouroboros.safety_records import (  # the return's words (``returned_head``) and the sources it copies
    CARD_CHECK as _CARD_CHECK, MIND_DECIDES as _MIND_DECIDES, SafetyNote, card_holding as _card, closed_exits as _closed,
    let_through_unread as _let_through, reasons as _reasons, returned_head as _returned_head, returned_sources,
    lent as _lent, returned_elsewhere as _returned_elsewhere, unread as _unread, waits_for_owner as _waits, SHOWN, OwnerView)
from ouroboros.peer_letters import check_peer_assignment, letter_evidence  # noqa: F401 - the letter seam is bound here
from ouroboros.remote_recipients import SEND_REFUSAL, checking  # what a check may send to a server engine
from ouroboros.safety_gates import (
    PROCESS_LEDGER_TOOLS, SAFE_SHELL_COMMANDS as SAFE_SHELL_COMMANDS, WRITE_CONDITIONAL_TOOLS,  # noqa: F401
    _normalize_resolved_python_subject, _normalize_safe_shell_subject,
    _split_shell_command as _split_shell_command, is_safe_workspace_write, redact_process_text,  # noqa: F401
)
from ouroboros.safety_gates import session_host_facts
from ouroboros.secret_masking import (UNVERIFIED_SETTING_REFERENCE as _UNVERIFIED_SETTING_REFERENCE,  # noqa: F401 - fixture seam
                                     call_mask_walk,
                                     configured_secret_values, masked_form_value, masked_setting_references,
                                     opaque_argument, redact_pem_private_keys, unique_shown_key)

from ouroboros.safety_records import (
    _safety_drive_root, _record_safety_usage, _emit_durable_safety_event, _emit_safety_mode_skip, coalesce_verdicts,
    safety_check_wait, verdict_history_bytes, parse_safety_response as _parse_safety_response,
    _JUDGED, _PRIOR_LOCK, _PRIOR_VERDICTS, _RETURNED, _drop, _prior_key, _root_id, _track_returned, _work_key,
    answer_name as _answer_name, cards_to_supersede as _cards_to_supersede, drop_stale_prior as _drop_stale_prior,
    owner_card as _owner_card,
    owner_card_matches as _owner_card_matches, owner_rows_with_ids as _owner_rows_with_ids,
    owner_seen as _owner_seen, owner_yes as _owner_yes, prior_snapshot as _prior_snapshot,  # noqa: F401 - _owner_yes: card seam
    record_dangerous_override, subject_digest as _subject_digest, superseded_cards as _superseded_cards,
    tell_owner_over_flag, audited as _audited, WorkFlags, destination_lines as _destination_lines,
)
from ouroboros.safety_records import clear_safety_work  # noqa: F401 - public re-export for task_results
from ouroboros.consciousness_authority import work_kind, effective_runtime_mode

log = logging.getLogger(__name__)

# Policy constants.

POLICY_SKIP = "skip"
POLICY_CHECK = "check"
POLICY_CHECK_CONDITIONAL = "check_conditional"
POLICY_VALUES = frozenset({POLICY_SKIP, POLICY_CHECK, POLICY_CHECK_CONDITIONAL})

# A tool with neither a table entry nor a valid declaration (every extension
# and MCP tool among them) gets one cheap LLM recheck.
DEFAULT_POLICY = POLICY_CHECK

# Protected per-tool policy. It outranks a built-in's own declaration
# (``ToolEntry.safety_policy``), so editing a tool module never lowers a listed
# tool. Each built-in has exactly one home, here or its declaration
# (invariant-tested).
TOOL_POLICY: Dict[str, str] = {
    "inspect_harness": POLICY_SKIP,
    "inspect_subagent": POLICY_SKIP,
    "maintain_harness": POLICY_SKIP,
    "read_file": POLICY_SKIP,
    "list_files": POLICY_SKIP,
    "chat_history": POLICY_SKIP,
    "recent_tasks": POLICY_SKIP,
    "live_roots": POLICY_SKIP,
    "knowledge_read": POLICY_SKIP,
    "memory_read": POLICY_SKIP,
    "knowledge_list": POLICY_SKIP,
    "journal_read": POLICY_SKIP,
    "workpad_read": POLICY_SKIP,
    "web_search": POLICY_SKIP,
    "codebase_health": POLICY_SKIP,
    "search_code": POLICY_SKIP,
    "query_code": POLICY_SKIP,
    "query_data": POLICY_SKIP,
    "list_available_tools": POLICY_SKIP,
    "memory_map": POLICY_SKIP,
    "analyze_screenshot": POLICY_SKIP,
    "vlm_query": POLICY_SKIP,
    "generate_image": POLICY_SKIP,
    "list_image_models": POLICY_SKIP,
    "recover_image": POLICY_SKIP,
    "view_image": POLICY_SKIP,
    "ocr_pdf": POLICY_SKIP,
    "youtube_transcript": POLICY_SKIP,
    "extract_video_frames": POLICY_SKIP,
    "browse_page": POLICY_SKIP,
    "browser_action": POLICY_SKIP,
    "github_read": POLICY_SKIP,
    "plan_task": POLICY_SKIP,
    "finish_task": POLICY_SKIP,
    "review_status": POLICY_SKIP,
    "get_task_result": POLICY_SKIP,
    "peek_task": POLICY_SKIP,
    "wait_task": POLICY_SKIP,
    "wait_tasks": POLICY_SKIP,
    "await_messages": POLICY_SKIP,
    "continue_in_background": POLICY_SKIP,
    "pause_task": POLICY_CHECK, "resume_task": POLICY_CHECK, "continue_task": POLICY_CHECK,
    "list_projects": POLICY_SKIP,
    "switch_model": POLICY_SKIP,
    "service_status": POLICY_SKIP,
    "service_logs": POLICY_SKIP,

    "write_file": POLICY_CHECK_CONDITIONAL,
    "edit_text": POLICY_CHECK_CONDITIONAL,
    "apply_patch": POLICY_CHECK_CONDITIONAL,
    "edit_batch": POLICY_CHECK_CONDITIONAL,
    "commit_reviewed": POLICY_SKIP,
    "vcs_commit_reviewed": POLICY_SKIP,
    "knowledge_write": POLICY_SKIP,
    "chronicle_write": POLICY_SKIP,
    "memory_mark": POLICY_SKIP,
    "journal_write": POLICY_SKIP,
    "workpad_write": POLICY_SKIP,
    "update_focus": POLICY_SKIP,
    "tree_note": POLICY_SKIP,
    "tree_read": POLICY_SKIP,
    "start_task": POLICY_CHECK,
    "move_to_project": POLICY_SKIP,
    "tell_task": POLICY_SKIP,  # a relay between my own works: the send it leads to is checked where it happens
    "update_scratchpad": POLICY_SKIP,
    "update_identity": POLICY_SKIP,
    "update_world": POLICY_SKIP,
    "memory_update_registry": POLICY_SKIP,
    "vcs_pull_ff": POLICY_SKIP,
    "vcs_restore": POLICY_SKIP,
    "vcs_revert": POLICY_SKIP,
    "vcs_rollback": POLICY_SKIP,

    "schedule_subagent": POLICY_SKIP,
    "manage_schedules": POLICY_SKIP,
    "schedule_followup": POLICY_CHECK,
    "delegate_start": POLICY_SKIP,
    "delegate_wait": POLICY_SKIP,
    "delegate_cancel": POLICY_SKIP,
    "delegate_answer": POLICY_SKIP,
    "delegate_message": POLICY_SKIP,
    "cancel_task": POLICY_SKIP,
    "set_task_retention": POLICY_SKIP,  # a retention fact on the owner's own held words; never deletes
    "resume_child_task": POLICY_SKIP,
    "discard_child_result": POLICY_SKIP,
    "override_delegation_constraint": POLICY_SKIP,
    "request_restart": POLICY_SKIP,
    "prepare_self_change": POLICY_SKIP,
    "request_deep_self_review": POLICY_SKIP,
    "set_tool_timeout": POLICY_SKIP,
    "toggle_evolution": POLICY_SKIP,
    "toggle_consciousness": POLICY_CHECK,
    "promote_to_stable": POLICY_SKIP,
    "send_user_message": POLICY_SKIP,
    "send_photo": POLICY_SKIP,
    "send_video": POLICY_SKIP,
    "send_file": POLICY_SKIP,
    "send_links": POLICY_SKIP,
    "presence_cancel_work": POLICY_SKIP,
    "configure_presence": POLICY_CHECK,
    "escalate": POLICY_SKIP,
    "forward_to_worker": POLICY_SKIP,  # a relay, like tell_task
    "compact_context": POLICY_SKIP,
    "enable_tools": POLICY_SKIP,
    "preflight_review": POLICY_SKIP,
    "advisory_review": POLICY_SKIP,  # compat alias of preflight_review
    "review_change": POLICY_SKIP,
    "start_service": POLICY_CHECK_CONDITIONAL,
    "stop_service": POLICY_SKIP,

    "list_skills": POLICY_SKIP,
    "skill_review": POLICY_SKIP,
    "toggle_skill": POLICY_SKIP,
    "skill_exec": POLICY_CHECK,
    "skill_owner_action": POLICY_CHECK,
    "skill_preflight": POLICY_SKIP,

    "run_command": POLICY_CHECK_CONDITIONAL,
    "run_script": POLICY_CHECK_CONDITIONAL,
    "verify_and_record": POLICY_CHECK_CONDITIONAL,

    "compare_subagent_patches": POLICY_SKIP,

    "integrate_subagent_patch": POLICY_SKIP,  # taking in a helper's work: a check saw the call, never the patch;
    "integrate_delegated_patch": POLICY_SKIP,  # the tool's own gates read its paths and this caller's write rights
    "fetch_pr_ref": POLICY_CHECK,
    "create_integration_branch": POLICY_CHECK,
    "cherry_pick_pr_commits": POLICY_CHECK,
    "stage_adaptations": POLICY_CHECK,
    "stage_pr_merge": POLICY_CHECK,
    "submit_skill_to_hub": POLICY_CHECK,
    "github_write": POLICY_CHECK,
    "pr_merge": POLICY_CHECK,

    "set_next_wakeup": POLICY_SKIP,
    "place_reply": POLICY_CHECK,
}
# A read-mostly tool's named actions that change something: checked whatever the tool's own policy says.
CHECKED_ACTIONS = {"manage_schedules": ("create", "update", "restore"), "manage_project_folder": ("clear", "choose"),
                   "browser_action": ("evaluate",)}


# LLM check plumbing.

def _get_safety_prompt() -> str:
    """The Supervisor's prompt, ``prompts/SAFETY.md``; one that cannot be loaded is a missing reading, never a
    stand-in."""
    try:
        return (pathlib.Path(__file__).parent.parent / "prompts" / "SAFETY.md").read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"its prompt prompts/SAFETY.md could not be loaded: {exc}") from exc


# Safety-supervisor prompt-cache TTL. The SAFETY.md system prefix is byte-stable and
# dominates this lane's input, but the gaps between checks are set by how long the
# PRECEDING tool ran — a subagent wave, a test suite or a review round routinely puts
# minutes between two consecutive checks, so the provider's 5-minute default would
# re-pay the write multiplier several times per task. The 1h tier pays the higher write
# once and reads at 0.1x for the rest of the hour; it breaks even against 5m after the
# second expiry, which a task-length run of ~46 checks passes with room to spare.
_SAFETY_CACHE_TTL = "1h"


# Secret redaction.

# Segment matching avoids false positives like ``override_author``.
_SECRET_KEY_SEGMENTS = frozenset({
    "key",  # only together with prefix segment — see _is_secret_key
    "apikey",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "credentials",
    "cookie",
    "authorization",
})

# Prefix+suffix shapes treated as credential keys.
_SECRET_KEY_COMBO = frozenset({
    ("api", "key"),
    ("access", "key"),
    ("access", "token"),
    ("auth", "token"),
    ("auth", "key"),
    ("session", "token"),
    ("refresh", "token"),
})


def _is_secret_key(key: str) -> bool:
    """Segment-aware credential-key classifier."""
    segments = [s for s in re.split(r"[_\-]+", str(key).lower()) if s]
    if not segments:
        return False
    seg_set = set(segments)
    if any(seg in _SECRET_KEY_SEGMENTS and seg != "key" for seg in seg_set):
        return True
    for i in range(len(segments) - 1):
        if (segments[i], segments[i + 1]) in _SECRET_KEY_COMBO:
            return True
    # ``key`` alone is too ambiguous; count it only in combinations.
    return False

# Known inline secret shapes. Do not boundary-anchor sk-/pk-/rk-/gh* tokens:
# over-redaction is acceptable, under-redaction is not.
_SECRET_INLINE_PATTERNS = (
    re.compile(r"(sk|pk|rk|gh[opsu])[-_][A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}", re.IGNORECASE),
    re.compile(r"\bapi[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9._\-]{16,}['\"]?", re.IGNORECASE),
)
# Process argument values: a token attached to a short option (``-H<token>``, ``-t<token>``) has no word boundary
# before it. Only that position is unanchored, so an operand such as ``~/network_storage…`` stays readable.
_EMBEDDED_TOKEN_RE = re.compile(r"""(?:^|(?<=[\s"'=,;|&(]))(?P<opt>-[A-Za-z])(?:(?:sk|pk|rk|gh[opsu])[-_]"""
                                r"[A-Za-z0-9_\-]{16,}|xox[baprs]-[A-Za-z0-9\-]{10,})")
# Dict keys keep word-boundary anchoring on sk-/pk-/rk-/gh* so snake_case schema keys
# (e.g. target_work_owner_instructions) are never mangled while token-shaped keys still redact.
_SECRET_KEY_INLINE_PATTERNS = (
    re.compile(r"\b(sk|pk|rk|gh[opsu])[-_][A-Za-z0-9_\-]{16,}"),
    *_SECRET_INLINE_PATTERNS[1:],
)


def _redact_secret_value(value: Any) -> Any:
    """Return a JSON-serializable redaction marker for a sensitive value."""
    if isinstance(value, str) and value:
        return f"[REDACTED: {len(value)} chars]"
    if value in (None, "", 0, False):
        return value
    return "[REDACTED]"


def _normalized_action(arguments: Any) -> str:
    """Canonicalize action argument matching handler semantics (strip + lower)."""
    return str(arguments.get("action") or "").strip().lower() if isinstance(arguments, dict) else ""


def _verified_setting_names() -> frozenset:
    """Names the current effective Settings hold (keys only, never values); empty when unreadable."""
    try:
        from ouroboros import config  # the current reader, never one bound at import
        settings = config.selection_settings(settings_reader=config.load_settings)
        return frozenset(key for key in settings if isinstance(key, str))
    except Exception:
        return frozenset()


def _redact_secrets_in_arguments(
    arguments: Any, *, tool_name: str = "", configured_secrets: Optional[Tuple[str, ...]] = None,
) -> Any:
    """Redact secret-like keys, browser form fill values, and inline secret shapes from tool arguments."""
    is_process = tool_name in PROCESS_LEDGER_TOOLS
    secrets_snap = configured_secret_values() if configured_secrets is None else configured_secrets

    def _walk(value: Any, *, depth: int = 0) -> Any:
        if isinstance(value, dict):
            out: Dict[Any, Any] = {}
            for k, v in value.items():
                rk = unique_shown_key(out, _redact_secrets_in_text(k, configured_secrets=secrets_snap, for_key=True, for_process=is_process) if isinstance(k, str) else k)
                rule = opaque_argument(tool_name, arguments, k) if depth == 0 else ""
                if rule == "form_value":
                    out[rk] = masked_form_value(v)
                elif rule == "setting_references":
                    # Only a name the current Settings hold is shown; anything else (a pasted value, a malformed map)
                    # is masked without an echo. The call is unchanged: dispatch still resolves or refuses it.
                    own = isinstance(v, dict) and all(isinstance(n, str) and n in SETTINGS_DEFAULTS for n in v.values())
                    out[rk] = masked_setting_references(  # a product name needs no read
                        v, SETTINGS_DEFAULTS if own else _verified_setting_names(),
                        key=lambda sk: _redact_secrets_in_text(sk, configured_secrets=secrets_snap, for_key=True, for_process=True) if isinstance(sk, str) else sk,
                        name=lambda sv: _redact_secrets_in_text(sv, configured_secrets=secrets_snap, for_process=True))[0]
                elif _is_secret_key(k):
                    out[rk] = _redact_secret_value(v)
                else:
                    out[rk] = _walk(v, depth=depth + 1)
            return out
        if isinstance(value, (list, tuple)):
            return [_walk(v, depth=depth + 1) for v in value]
        if isinstance(value, str):
            return _redact_secrets_in_text(value, configured_secrets=secrets_snap, for_process=is_process)
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        return _redact_secrets_in_text(repr(value), configured_secrets=secrets_snap, for_process=is_process)

    try:
        return _walk(arguments)
    except Exception:
        return {"_redacted": "[REDACTION_FAILED]"}


def _redact_secrets_in_text(
    text: str, *, configured_secrets: Optional[Tuple[str, ...]] = None, for_key: bool = False, for_process: bool = False,
) -> str:
    """Strip PEM/PGP key bodies, structured credentials, and configured secrets (shell-safe when ``for_process``)."""
    secrets_snap = configured_secret_values() if configured_secrets is None else configured_secrets
    patterns = _SECRET_KEY_INLINE_PATTERNS if for_key else _SECRET_INLINE_PATTERNS
    if for_process:  # an attached-option token is a value's shape, never a key's
        return redact_process_text(text, configured_secrets=secrets_snap,
                                   rules=() if for_key else ((_EMBEDDED_TOKEN_RE, r"\g<opt>[REDACTED]"),))
    from ouroboros.redaction import redact_projection

    walk = call_mask_walk(text, secrets_snap)  # every rule reads the original text's configured values in place
    redacted = redact_projection(redact_pem_private_keys(text, walk=walk), walk=walk).value
    for pattern in patterns:
        redacted = walk.substitute(pattern, "[REDACTED]", redacted)
    return walk.finish(redacted)


_SAFETY_SUBJECT_CHAR_BUDGET = 250_000  # complete call reviewed verbatim; oversize is refused, never truncated


def _render_subject_json(
    arguments: Any, *, compact: bool = False, tool_name: str = "", configured_secrets: Optional[Tuple[str, ...]] = None,
) -> str:
    """Serialize the redacted value as the check prompt embeds it (``compact``: no insignificant whitespace)."""
    safe_args = _redact_secrets_in_arguments(arguments, tool_name=tool_name, configured_secrets=configured_secrets)
    try:
        rendered = json.dumps(safe_args, default=repr, ensure_ascii=False, **({"separators": (",", ":")} if compact else {"indent": 2}))
    except Exception:
        rendered = repr(safe_args)
    # A lone surrogate (a validly PARSED \ud800 escape in tool args) survives
    # json.dumps but is unencodable UTF-8 and would explode the provider send
    # downstream; the prompt is a rendering, so substitute rather than crash.
    return rendered.encode("utf-8", "replace").decode("utf-8")


# Mandatory evidence must fit; a work's returned and held calls keep their own bound, the oldest leaving first.
_SAFETY_BUNDLE_BYTE_BUDGET = 512_000
_SAFETY_PRIOR_BYTE_BUDGET = 64_000
_PENDING_NOTE = ("host fact: the last call through this tool this process checked for this work was returned at "
                 "this level and none through it was let through here since; that reading's reasons and sources stay "
                 "with the task it was returned to. The present call may be its changed version")


class _Assessment(tuple):
    """Keep the public pair ABI while distinguishing flags from missing readings (``cause``: why none was reached); a
    flag carries what its reading read (``sources``, ``returned_sources``) and my human's rows as its bundle was built
    from them (``owners``, an ``OwnerView``)."""
    def __new__(cls, allowed, message, *, status="", verdicts=(), destination="", cause="", sources=None, owners=None):
        result = super().__new__(cls, (allowed, message))
        result.status, result.verdicts, result.destination, result.cause = status, tuple(verdicts), destination, cause
        result.sources, result.owners = sources or {}, owners
        return result


def _authoring_call(ctx):
    """The step that authored this tool call: the model call (the loop's ``_current_llm_call_meta``), else a live
    call's tool round (``_live_tool_step``); "" when unknown, which is never the same step."""
    meta = getattr(ctx, "_current_llm_call_meta", None)
    return str((meta.get("llm_call_id") if isinstance(meta, dict) else "") or getattr(ctx, "_live_tool_step", "") or "")


def _remember(ctx, digest, tool_name, assessment, *, flagged="", gate="", held="", owner=None, read="", superseded=None,
              observed=None, generation="", flag_snapshot=None, winner=None):
    """Keep a returned call (``flagged``: its level) or a held one (``held``: UNAVAILABLE or TOO_LARGE), with its
    verdicts, the step and task that authored it and, for a flag, what its readings saw of my human's rows (``owner``,
    ``_owner_seen``), any card answers a flagged reading superseded (``superseded``), what the reading read
    (``read``: the line and addresses ``returned_sources`` named, never the sources' words) and, for declared words,
    their words-and-destination key (``gate``); the extension generation and shared flag snapshot bind that reading. Keyed per
    task inside the work so siblings never overwrite each other;
    past the byte bound the oldest calls leave first, never the newest. None reaches a reading. A flag stored in the
    slot since this check read it (not ``observed``) is a newer objection: a hold never replaces it, and a flag merges
    with it (the stricter level with its read line, either gate and superseded card, seen only my human's rows both
    readings saw). Returns the level kept, True for a hold, False when nothing is kept."""
    key = _work_key(ctx)
    if not key:
        return False
    task_id = str(getattr(ctx, "task_id", "") or "")
    slot = _prior_key(key, task_id, digest)
    with _PRIOR_LOCK:
        rows = _PRIOR_VERDICTS.pop(key, {})
        before, call = rows.pop(slot, {}), _authoring_call(ctx)
        effective = list(assessment.verdicts)
        if observed is not None and before.get("flagged") and before is not observed:  # its step returned it last
            call = before.get("llm_call_id", call)
            if held:
                rows[slot], _PRIOR_VERDICTS[key] = before, rows
                return True
            stricter = before["flagged"] == "DANGEROUS" != flagged
            if stricter:
                flagged, read = "DANGEROUS", before.get("read", "")
                effective = list(before.get("effective") or before.get("verdicts") or ())
            gate, superseded = gate or before.get("gate", ""), {*(superseded or ()), *before.get("superseded_cards", ())}
            owner = owner if owner is None else set(owner) & set((before.get("owner_words") or {}).get("seen", ()))
            flag_snapshot = None  # neither snapshot alone proves a merged verdict current
        rows[slot] = {"digest": digest, "tool": tool_name,
                      "verdicts": coalesce_verdicts(before.get("verdicts", ()), assessment.verdicts),
                      **({"effective": effective} if effective else {}),
                      **({"flagged": flagged} if flagged else {"held": held} if held else {}),
                      "llm_call_id": call, "task_id": task_id,
                      **({"gate": gate} if gate else {}), **({"read": read} if read else {}),
                      **({"generation": generation} if generation else {}),
                      **({"flag_snapshot": flag_snapshot} if flag_snapshot is not None else {}),
                      **({"owner_words": {"seen": sorted(owner)}} if owner is not None else {}),
                      **({"superseded_cards": sorted(superseded)} if superseded else {})}
        while len(rows) > 1 and verdict_history_bytes(rows) > _SAFETY_PRIOR_BYTE_BUDGET:
            _drop(key, rows, next(iter(rows)))
        _PRIOR_VERDICTS[key] = rows
        while len(_PRIOR_VERDICTS) > 512:
            _JUDGED.pop(_PRIOR_VERDICTS.popitem(last=False)[0], None)  # an evicted work's calls are read afresh
        if winner is not None and slot in rows:
            winner.update(status=rows[slot].get("flagged", ""), verdicts=list(rows[slot].get("effective") or ()),
                          read=rows[slot].get("read", ""))
    return rows[slot].get("flagged") or True


def _runtime_mode(ctx):
    return effective_runtime_mode(get_runtime_mode(), getattr(ctx, "task_metadata", None))


def _needs_checker(ctx):
    return bool(str(runtime_setting("OUROBOROS_MODEL_SAFETY", "") or "").strip()) or (
        coverage_kind(getattr(ctx, "task_metadata", None)) == "consciousness"
        and get_safety_mode("consciousness") == "full")


def _hold(ctx, tool_name, reason, *, status="UNAVAILABLE", again="", facts=None):
    """Hold this one call: no reading was reached (``_unread``); ``facts``: sizes or a refusal's basis, never words."""
    _emit_durable_safety_event(ctx, {"type": "safety_hold", "tool": tool_name, "reason": reason, "hold": status, **(facts or {})})
    return _Assessment(False, _unread(reason, status, again), status=status, cause=reason)


def _declared_speech(tool_name, effect):
    """Words the host knows before any verdict, from declarations only: the automatic reply, a letter to a linked
    Ouroboros or a ``message`` effect (a connector's ``sends.when`` included); never an argument name."""
    return tool_name in ("place_reply", "delegate_to_ouroboros", "message_ouroboros") or effect.effect == "message"


def _exact_call(tool_name, arguments):
    """A call as my human's card quotes it when it declares no words or destination of its own: the whole call.

    A credential in it is masked as the checker saw it; the card then also holds the original call's digest, so an
    answer still approves this exact call and no other that masks the same way."""
    shown = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    masked = json.dumps(_redact_secrets_in_arguments(arguments, tool_name=tool_name), ensure_ascii=False,
                        sort_keys=True, default=str) if isinstance(arguments, dict) else shown
    if masked == shown:
        return f"{tool_name} {shown}"
    return f"{tool_name} {masked} · call {_subject_digest(tool_name, arguments)[:24]}"


def _speech_routes(row):
    """A route identifies the delivery, not the tool or place; without a room, keep the place as scope."""
    return [tuple(route[key] for key in ("provider", "account_id", "conversation_id", "thread_id"))
            for route in row.get("routes", ()) if route["conversation_id"]] or [(row["place_id"],)]


def _exit_subject(ctx, tool_name, arguments, effect, ext_tool=None, *, bound_write_digest=""):
    """What my human's card must hold, as ``(words, destinations, exact, speech)``: declared words with every place and
    address the call changes, else the exact call: any other call, words naming none, or addressees the host cannot
    tell apart (an unreadable member or place store, several accounts, unpaired threads). A place the words land in is
    a line per route (``card_audiences``), never a label; any other address one typed line of the parts its call names
    and its bound descriptor's connector (``card_recipient``, ``card_group``). ``speech`` keys each one spoken to."""
    from ouroboros.place_guard import call_place_facts
    from ouroboros.safety_records import card_audiences, card_group, card_recipient
    from ouroboros.tool_effects import argument_value, connector_of, declared_recipients, target_values, unread_targets

    if _declared_speech(tool_name, effect):
        words = argument_value(arguments, effect.text or "text")
        facts = call_place_facts(ctx, tool_name, arguments, ext_tool=ext_tool, routes=True) or {}
        operation, scope = facts.get("effect") or "message", connector_of(tool_name, ext_tool)
        rows = [row for row in facts.get("places") or [] if set(row.get("effects") or (operation,)) - {"read"}]
        lands = [row for row in rows if row.get("place_label") and operation in (row.get("effects") or (operation,))]
        heard = {row.get("place_id") for row in facts.get("touches") or () if row.get("effect") == operation}
        spoken = [row for row in lands if "target" in (row.get("via") or ("target",)) or row["place_id"] in heard]
        aimed = [row for row in lands if {"target", "account"} & set(row.get("via") or ("target",))]
        owned = {(r["conversation_id"], r["thread_id"], r["account_id"]) for p in aimed for r in p.get("routes") or ()}
        room, topic = (effect.conversation, effect.thread) if effect.effect else ("conversation_id", "thread_id")
        named, unpaired = declared_recipients(facts.get("targets") or target_values(effect, arguments), room, topic,
                                              covered=owned)  # a built-in's words take its place's route (place_guard)
        recipients = [card_recipient(*recipient, scope) for recipient in named]
        unread = facts.get("problem") or facts.get("places_unreadable") or unread_targets(effect, arguments) or unpaired
        touched = {card_group(row["effect"], row["conversation"], row.get("account", ""), row.get("thread", ""), scope):
                   row for row in facts.get("touches") or () if row.get("effect") != "read"}  # a read changes nothing
        groups = list(touched)
        if tool_name == "delegate_to_ouroboros":  # it starts and funds work there too: the rest of the operation
            groups.append(_exact_call(tool_name, {key: arguments[key] for key in arguments if key != "text"}))
        audiences = [line for row in lands if row in aimed or row in spoken for line in card_audiences(row)]
        destinations = list(dict.fromkeys(audiences + recipients + groups))
        placed = {row["place_id"] for row in spoken}  # a group speaking where a place hears it is that place's route
        speech = sorted({route for row in spoken for route in _speech_routes(row)}) + sorted({*recipients, *(
            line for line, row in touched.items() if row["effect"] == operation and row.get("place_id") not in placed)})
        if isinstance(words, str) and words.strip() and speech and not unread:  # a card names where words are spoken
            return words, destinations, False, speech
    exact = _exact_call(tool_name, arguments) + (f" · checked call {bound_write_digest}" if bound_write_digest else "")
    if tool_name == "browser_action" and (held := _held_document(ctx)):  # the document it was read on, as held
        page = held.page
        exact += (f" · on {page['origin']}{page['path']}" if page else "") + (
            f" · document {_subject_digest('browser_document', held.identity)[:12]}")
    return exact, [tool_name], True, []


def _words_key(subject):
    """Declared words and every addressee (``speech``: places' routes, then each other address by its typed line) apart
    from tool and arguments, so a wait for my human never re-rolls via another door or request_id; "" if exact."""
    return "" if subject[2] else _subject_digest("words", [subject[0], subject[3] or sorted(subject[1])])


def _build_check_prompt(tool_name, arguments, messages=None, *, args_json=None, ctx=None, resolved_binding=None,
                        evidence=None, ext_tool=None, configured_secrets=None):
    """Fixed host evidence, with authorship separate from semantic authorization. ``evidence`` (a dict) receives
    the destinations and notes resolved here, so a refusal names them without resolving them again; an extension
    call's place facts come from the descriptor being dispatched (``ext_tool``), never a later publication."""
    from ouroboros.place_guard import place_evidence, safety_place_facts
    from ouroboros.consciousness_observation_views import mask_wake_opening_questions
    from ouroboros.tool_effects import mcp_sends_as, tool_says
    from ouroboros import presence_message_facts, safety_evidence

    owners = OwnerView(ctx, arguments) if ctx is not None else None  # my human's rows as this bundle reads them, one snapshot
    metadata = getattr(owners, "task_metadata", None) or {}
    kind = work_kind(metadata)
    focus = metadata.get("focus") or {}
    witnesses = {"witnesses": evidence["place_witnesses"]} if evidence is not None and "place_witnesses" in evidence else {}
    place = safety_place_facts(ctx, tool_name, arguments, ext_tool=ext_tool, **witnesses)
    place_ids = {row["place_id"] for row in place.get("places", []) if row.get("place_id")}
    said, link, letter = letter_evidence(ctx, metadata, place_ids)  # a linked Ouroboros occasioned it: who, link facts now
    # These built-ins name the place independently of the focus that occasioned the work.
    referenced = arguments.get("place_id") if tool_name in {"configure_presence", "place_reply"} else None
    if referenced and referenced not in place_ids:  # a resolved row already names its place
        place["place_id"] = referenced
        place_ids.add(referenced)
    # Each place's notes and circle words once, read now from the canonical store (a circle call adds its circle).
    notes = place_evidence(ctx, place, place_ids, tool_name, arguments)
    if tool_name == "place_reply":  # always a message; resolved rows already carry its route
        place["effect"] = "message"
        if not place.get("targets"):
            place["targets"] = {"destination": arguments.get("destination")}
    rows, target = safety_evidence.checked_call_evidence(owners, messages, resolved_binding, tool_name=tool_name)
    sources = safety_evidence.call_sources(rows, metadata, notes)
    occasion = "unknown"
    if metadata.get("schedule_writer_kind"):  # whose work; who supplied its text is its ``schedule_text`` sources' fact
        occasion = metadata["schedule_writer_kind"] + " work's schedule" + (f", work a {said} began" if said else "")
    elif focus:  # read at this check: a confirmation made after the admission ``focus`` records counts
        from ouroboros.presence_context import focus_occasion
        occasion = focus_occasion(ctx, said)
    elif metadata.get("wake_cause") == "own_clock":
        occasion = "own clock"
    elif letter:  # a linked Ouroboros wrote it: an agent author, never my human's door (peer_letters_api)
        occasion = said
    elif kind == "owner":
        occasion = next(("task API request" if row.get("source") == "api_request" else "continued task API request"
                         for row in sources if row.get("source") == "api_request" or row.get("kind") == "api_request"), "owner door")
    addressed = presence_message_facts.place_call_message(ctx, metadata, tool_name, arguments, place, ext_tool)
    secrets_snap = configured_secret_values() if configured_secrets is None else configured_secrets
    sources, raw_opening = mask_wake_opening_questions(ctx, sources, secrets_snap)
    # Whose credential an MCP call acts with (e.g. a server signed in as my human); connectors carry it per place.
    sends_as = {"sends_as": mcp} if tool_name.startswith("mcp_") and (mcp := mcp_sends_as(tool_name)) else {}
    with _PRIOR_LOCK:
        pending = (_RETURNED.get(_work_key(ctx), {}).get(tool_name) or {}).get("status", "")
    host_session = session_host_facts(ctx, tool_name)
    browser_page = held.page if tool_name == "browser_action" and (held := _held_document(ctx)) else {}
    bundle = {
        "work": {"kind": kind, "label": "linked Ouroboros" if letter else ("your work" if kind == "owner" else "consciousness"),
                 "root_task_id": _root_id(ctx), "task_id": getattr(ctx, "task_id", ""), "runtime_mode": _runtime_mode(ctx),
                 "consciousness_autonomy": metadata.get("consciousness_autonomy"), "now": utc_now_iso("seconds"),
                 **safety_evidence.own_repository(ctx)},
        "occasion": {"cause": occasion, "consciousness_cause": metadata.get("consciousness_cause"),
                     "origin_wake_task_id": metadata.get("origin_wake_task_id"), "focus": focus,
                     "sources": sources, "retained_host_sources": bool(owners and rows) or isinstance(getattr(owners, "_owner_directives", None), list), **link},
        "subject": {"tool": tool_name, **tool_says(ext_tool), "physical_target": target, "place": place, **sends_as, **addressed,
                    **({"browser_page": browser_page} if browser_page else {}),
                    **({"host_session_facts": host_session} if host_session else {}),
                    **({"returned_and_pending": {"note": _PENDING_NOTE, "status": pending}} if pending else {})},
        # Same snapshots as owner_rules_section and organization_rules_section; the policy file speaks for the latter.
        "standing_delegation": {"owner_rules": runtime_setting(OWNER_RULES_KEY, ""), "place_notes": notes,
                                **({"organization_rules": rules} if (rules := organization_rules()) else {})},
    }
    render = partial(_render_subject_json, configured_secrets=secrets_snap)
    render_args = partial(_render_subject_json, tool_name=tool_name, configured_secrets=secrets_snap)
    capture = (_runtime_mode(ctx), bundle, tool_name, arguments, args_json, render_args, raw_opening)
    if isinstance(evidence, dict):
        evidence.update(place=place, notes=notes, capture=capture, render=render, owners=owners)
    return check_prompt(render, capture)


def _classify_safety_parse_failure(msg: Dict[str, Any], usage: Optional[Dict[str, Any]]) -> str:
    """Keep empty, budget-truncated and malformed responses distinct in durable events:
    routing, output-limit and prompt problems need different fixes."""
    content = str((msg or {}).get("content") or "").strip()
    if not content:
        return "empty"
    if int((usage or {}).get("completion_tokens") or 0) >= get_safety_max_tokens():
        return "truncated"
    return "unparseable"


_LOCAL_ROUTING_KEYS = (
    "USE_LOCAL_MAIN",
    "USE_LOCAL_HEAVY",
    "USE_LOCAL_LIGHT",
    "USE_LOCAL_CONSCIOUSNESS",
    "USE_LOCAL_FALLBACK",
)


def _any_remote_provider_configured() -> bool:
    from ouroboros.provider_models import any_api_connection_configured

    return any_api_connection_configured()


def _any_local_routing_enabled() -> bool:
    return any(
        str(runtime_setting(k, "") or "").lower() in ("true", "1")
        for k in _LOCAL_ROUTING_KEYS
    )


def _light_model_has_reachable_provider(light_model: str) -> bool:
    """Return whether a network model's connection is reachable (its key, or a keyless endpoint)."""
    from ouroboros.provider_models import PROVIDER_KINDS, model_has_credentials, parse_model_route, provider_has_credentials

    light_model = light_model.removesuffix(" (local)")  # on this lane a part of the id, which no key depends on
    if parse_model_route(light_model).connection:
        return model_has_credentials(light_model)
    try:
        from ouroboros.pricing import infer_api_key_type
        key_type = infer_api_key_type(light_model)
    except Exception:  # pragma: no cover — defensive
        return True  # don't over-block on classifier failure
    return provider_has_credentials(key_type) if key_type in PROVIDER_KINDS else True


def _route_has_access(model: str, use_local: bool) -> bool:
    """Whether a deployment's Supervisor route may be asked: local and subscription routes may; an API route
    needs its connection's credential, the test ``_resolve_safety_routing`` applies to the Supervisor's own route."""
    return use_local or provider_for_model(model, use_local=False) == "claudexor" or _light_model_has_reachable_provider(model)


def _resolve_safety_routing(selection: tuple[str, bool] | None = None) -> Tuple[bool, bool, Optional[str]]:
    """Choose local/remote safety backend; unreachable fallback fails open.

    Only no-backend cases fail open with a ``SAFETY_NOTE``: no local lane and either no provider key or one not
    covering the light model's provider; a fallback local runtime that fails or is rate-limited, never a chain route
    (``_unanswered``). An explicit local runtime (``USE_LOCAL_LIGHT``) that fails holds."""
    light_model, local = safety_route() if selection is None else selection
    explicit = bool(str(runtime_setting("OUROBOROS_MODEL_SAFETY", "") or "").strip())
    local_light = str(runtime_setting("USE_LOCAL_LIGHT", "") or "").lower() in ("true", "1")
    # A following checker uses the selected model's actual lane; display text is not a routing decision.
    if local:
        inherited_main = not explicit and not local_light and not str(runtime_setting("OUROBOROS_MODEL_LIGHT", "") or "").strip()
        return True, inherited_main, None

    if provider_for_model(light_model, use_local=False) == "claudexor":
        # Subscription credentials and readiness belong to the model transport.
        return False, False, None

    remote_configured = _any_remote_provider_configured()
    if remote_configured and _light_model_has_reachable_provider(light_model):
        return False, False, None
    if not explicit and _any_local_routing_enabled():
        return True, True, None  # an inherited local fallback tolerates outage
    if remote_configured:
        return False, False, (f"its model's provider key is missing for {light_model}: other remote keys are set "
                              "but none covers this provider")

    return False, False, "no Safety model is available: neither remote provider keys nor local routing are configured"


# Retry only throughput limits, not every provider transient. Typed quota wins over 429;
# statusless errors use the shared text fallback. A body transient qualifies only as `rate_limit` (429).
_SAFETY_BODY_RATE_LIMIT_KIND = "rate_limit"

_SAFETY_RATE_LIMIT_BACKOFF_SEC = 2.0

# Binding-keyed storm latches for non-Auto routes; the engine orders Auto accounts.
# Vendor Retry-After overrides the default.
_SAFETY_STORM_COOLDOWN_SEC = 30.0
_SAFETY_STORM_UNTIL = 0.0
_LAST_MARKED_STORM_UNTIL = 0.0
_PRIMARY_STORMS: Dict[tuple, float] = {}
_CHAIN_STORMS: Dict[tuple, float] = {}


from ouroboros.failure_classification import SafetyRateLimited as _SafetyRateLimited

def _primary_storm_until(binding: tuple) -> float:
    from ouroboros.failure_classification import safety_primary_storm_until
    return safety_primary_storm_until(binding, _SAFETY_STORM_UNTIL, _LAST_MARKED_STORM_UNTIL, _PRIMARY_STORMS, now=time.time())

def _mark_storm(error: BaseException, binding: tuple, *, own: bool, fail_open: bool) -> None:
    if not isinstance(error, _SafetyRateLimited):
        return
    from ouroboros.failure_classification import safety_mark_storm_entry
    global _SAFETY_STORM_UNTIL, _LAST_MARKED_STORM_UNTIL
    updated = safety_mark_storm_entry(
        error, _safety_attempt_binding(_safety_attempt_route(error), binding),
        own=own, fail_open=fail_open, default_sec=_SAFETY_STORM_COOLDOWN_SEC,
        primary_storms=_PRIMARY_STORMS, chain_storms=_CHAIN_STORMS, current_global_until=_SAFETY_STORM_UNTIL,
        last_marked=_LAST_MARKED_STORM_UNTIL, now=time.time())
    if updated is not None:
        _SAFETY_STORM_UNTIL = _LAST_MARKED_STORM_UNTIL = updated


def _safety_rate_limit_reason(
    exc: Optional[Exception], usage: Optional[Dict[str, Any]], safe_error: str, *, is_auto: bool = True,
) -> Optional[str]:
    """Sanitized bounded description when THIS attempt was rate-limited, else None."""
    if exc is not None:
        from ouroboros.failure_classification import is_throughput_rate_limit, safety_claudexor_rate_limit_override
        handled, override = safety_claudexor_rate_limit_override(exc, safe_error, is_auto=is_auto)
        if handled:
            return override
        found = classify_llm_exception(exc, safe_error)
        if is_throughput_rate_limit(found.kind, found.status_code, safe_error, body_rate_limit_kind=_SAFETY_BODY_RATE_LIMIT_KIND):
            return f"{found.kind}: {safe_error}"[:300]
        return None
    body = usage.get("provider_error") if isinstance(usage, dict) else None
    if not isinstance(body, dict) or _body_is_quota_refusal(body) or str(body.get("kind") or "") != _SAFETY_BODY_RATE_LIMIT_KIND:
        return None
    return sanitize_tool_result_for_log(f"{body.get('kind')} (code={body.get('code')}): {body.get('message')}")[:300]


def _safety_rate_limit_backoff(ctx: Optional[Any]) -> None:
    """One bounded backoff, capped by the task deadline."""
    from ouroboros.failure_classification import safety_rate_limit_backoff_delay
    delay = safety_rate_limit_backoff_delay(_safety_deadline_epoch(ctx), _SAFETY_RATE_LIMIT_BACKOFF_SEC, now=time.time())
    if delay and delay > 0:
        time.sleep(delay)


def _rate_limited_outcome(
    ctx: Optional[Any], tool_name: str, error: _SafetyRateLimited, *, local_fallback: bool, first: Optional[dict] = None,
) -> "_Assessment":
    "Terminal outcome of a rate-limited check, split by lane; ``first``: the size refusal its repair retry followed."
    first = first or {}
    before = f"{first['reason']}; on its one repair retry, " if first else ""
    if local_fallback:
        log.warning(
            "Safety local-fallback rate-limited for %s; proceeding with warning: %s",
            tool_name, error,
        )
        cause = f"{before}the local fallback Safety Supervisor was rate-limited: {error}"
        opened = _Assessment(True, _let_through(cause), status="UNAVAILABLE", cause=cause)
        opened.audit = {"type": "safety_check_rate_limited", "tool": tool_name,  # said once it is let through
                        "action": "fail_open_local_fallback", "error": str(error), **first.get("facts", {})}
        return opened
    return _safety_unavailable_blocked(ctx, tool_name, str(error), attempts=error.attempts, before=before, first=first,
                                       retry_after_skipped=error.retry_after_skipped, retry_end=error.retry_end)


def _safety_unavailable_blocked(
    ctx: Optional[Any], tool_name: str, error: str, *, attempts: int = 2, before: str = "",
    first: Optional[dict] = None, retry_after_skipped: bool = False, retry_end: str = "",
) -> "_Assessment":
    'Rate-limited safety lane: BLOCK this one call with a typed non-verdict outcome (``_mark_storm`` closes the route).'
    from ouroboros.failure_classification import safety_rate_limited_shape_action
    first = first or {}
    shape, action = safety_rate_limited_shape_action(attempts, retry_after_skipped=retry_after_skipped, retry_end=retry_end)
    log.error("Safety check rate-limited for %s (%s); blocking unchecked: %s", tool_name, shape, error)
    _emit_durable_safety_event(ctx, {"type": "safety_check_rate_limited", "tool": tool_name, "action": action,
                                     "error": error, **first.get("facts", {})})
    # Keep provider text off the first line, where readers classify outcome markers.
    cause = before + "its provider is rate-limited" + (f"; {shape}" if retry_end == "attempt_limit" else "")
    return _Assessment(False, f"{_unread(cause, again=first.get('again', ''))}\n(provider error: {error})",
                       status="UNAVAILABLE", cause=cause)


def _subject_too_large_blocked(ctx: Optional[Any], tool_name: str, subject_chars: int) -> "_Assessment":
    'Over-budget subject: no reading, and never a truncated one (a partially read call must never run).'
    log.error(
        "Safety subject for %s is %d chars (budget %d); refusing the unreviewable call",
        tool_name, subject_chars, _SAFETY_SUBJECT_CHAR_BUDGET,
    )
    _emit_durable_safety_event(ctx, {
        "type": "safety_subject_too_large", "tool": tool_name,
        "subject_chars": int(subject_chars),
        "budget_chars": _SAFETY_SUBJECT_CHAR_BUDGET,
    })
    cause = (f"its arguments serialize to {subject_chars:,} characters, above the {_SAFETY_SUBJECT_CHAR_BUDGET:,} it "
             "reads in one prompt; nothing was truncated")
    return _Assessment(False, _unread(cause, "TOO_LARGE"), status="TOO_LARGE", cause=cause)


def _safety_model_call(
    *, client: Any, ctx: Optional[Any], tool_name: str, light_model: str,
    use_local: bool, call_type: str, user_prompt: str, on_usage: Any,
    model_role: str = "safety", effort: str = "low", account: Optional[str] = None,
    processing: Optional[str] = None, attempts_limit: int = 2, system_prompt: Optional[str] = None,
    latch: bool = True, wait_for_resources: Optional[bool] = None, slot_watch: SafetySlotWatch | None = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """ONE safety model call, with ONE bounded retry when the provider rate-limits it.

    ``latch`` consults the storm latch (the Supervisor's own route only); ``wait_for_resources=False`` returns a
    quota or sign-in refusal at once, so a configured route after this one can answer first."""
    from ouroboros import model_concurrency
    from ouroboros.llm_observability import chat_observed
    from ouroboros.tools.review_helpers import cached_prompt_blocks
    if model_role == "safety":
        from ouroboros.model_slots import resolve_processing_preference, route_binding
        from ouroboros.model_wait import current_model_wait
        if account is None:  # the account of the binding sent: none on a key or the local runtime
            overrides = getattr(current_model_wait(), "overrides", None)
            account = route_binding(light_model, use_local, "safety", overrides=overrides)[2]
        if processing is None:
            processing = resolve_processing_preference("safety")

    from ouroboros.failure_classification import (
        extract_retry_after_sec, is_claudexor_auto_binding, safety_overload_fast_retry, safety_retry_backoff_step,
    )
    binding = (light_model, use_local, account or "")
    if latch and time.time() < _primary_storm_until(binding):
        raise _SafetyRateLimited("safety lane cooling down after a recent rate-limit storm; no attempt made", latched=True)
    with safety_check_wait(ctx, tool_name), checking(), safety_slot_watch(slot_watch):
        reason, fast_retry, last_retry_after, attempts, last_overload, ra_skipped, physical = "", False, None, 0, None, False, 0
        route: dict = {}
        for attempt in range(attempts_limit):
            if attempt:
                deadline = _safety_deadline_epoch(ctx)
                if deadline is not None and time.time() >= deadline:
                    break  # the task deadline is spent: the retry would be a paid call past it
                if not fast_retry:
                    ok_retry, ra_skipped = safety_retry_backoff_step(
                        ctx, deadline, _SAFETY_RATE_LIMIT_BACKOFF_SEC, last_retry_after, _safety_rate_limit_backoff, now=time.time())
                    if not ok_retry or (deadline is not None and time.time() >= deadline):
                        break
            fast_retry = False
            physical += 1
            exc: Optional[Exception] = None
            msg: Dict[str, Any] = {}
            usage: Optional[Dict[str, Any]] = None
            try:
                deadline = _safety_deadline_epoch(ctx)
                # The physical sender takes the provider slot; this only carries the deadline. The same
                # task deadline that ends the slot wait and the retry also bounds the send (#572).
                with model_concurrency.model_call_scope(light_model, use_local, deadline):
                    msg, usage = chat_observed(
                        client,
                        drive_root=_safety_drive_root(ctx),
                        task_id=str(getattr(ctx, "task_id", "") or "safety"),
                        call_type=call_type,
                        # Stable, tool-free SAFETY.md prefix; subject remains uncached.
                        messages=[
                            {"role": "system", "content": cached_prompt_blocks(
                                (system_prompt if system_prompt is not None else _get_safety_prompt()), ttl=_SAFETY_CACHE_TTL)},
                            {"role": "user", "content": user_prompt},
                        ],
                        model=light_model, use_local=use_local,
                        max_tokens=get_safety_max_tokens(), reasoning_effort=effort,
                        timeout=get_safety_call_timeout_sec(),
                        model_role=model_role, model_account_override=account, processing_preference=processing,
                        wait_for_resources=(not mode_has_unrestricted_agency(_runtime_mode(ctx))
                                            if wait_for_resources is None else wait_for_resources),
                        default_response_format={"type": "json_object"},
                        **({"caller_dispatch_deadline_ts": deadline} if deadline is not None else {}),
                    )
            except Exception as e:
                from ouroboros.llm_claudexor import propagate_model_error
                propagate_model_error(e)
                exc = e
            route = _safety_attempt_route(exc if exc is not None else usage)
            if (actual := _safety_attempt_binding(route, binding)) != binding:
                light_model, use_local, account = binding = actual
                reason, attempts, last_retry_after, last_overload = "", 0, None, None
            processing = route.get("processing_preference", processing)
            safe_error = sanitize_tool_result_for_log(f"{type(exc).__name__}: {exc}") if exc else ""
            rate_limited = _safety_rate_limit_reason(exc, usage, safe_error, is_auto=is_claudexor_auto_binding(binding))
            on_usage(usage)
            if rate_limited is None:
                if safety_overload_fast_retry(exc, binding=binding) and attempt < attempts_limit - 1:
                    fast_retry, last_overload = True, exc
                    log.warning("Safety check overloaded for %s (fast sibling retry): %s", tool_name, safe_error)
                    continue
                if exc is not None:
                    raise exc
                return msg, usage
            reason, attempts = rate_limited, attempts + 1
            last_retry_after = extract_retry_after_sec(exc) if exc is not None else last_retry_after
            log.warning("Safety check rate-limited for %s on %s (%d on this route): %s", tool_name, light_model, attempts, reason)
        if attempts == 0 and last_overload is not None:
            raise last_overload
        retry_end = "" if physical < attempts_limit else (
            "retried_binding" if attempts >= 2 or last_overload is not None else "attempt_limit")
        error = _SafetyRateLimited(reason, attempts=attempts, retry_after_sec=last_retry_after,
                                   retry_after_skipped=ra_skipped, retry_end=retry_end)
        error.model_role_route = route
        raise error


def _safety_routes(model: str, use_local: bool, overrides: Optional[dict] = None) -> List[Tuple[str, bool, str, tuple]]:
    """The Supervisor's route, then the owner's resilience chain (``OUROBOROS_MODEL_FALLBACKS`` on the
    ``USE_LOCAL_FALLBACK`` lane, as the main loop walks it), each complete binding once: the effective model and
    locality a live wait-card switch gives the role (what is sent, recorded and charged), its role, its binding.
    A deployment's checker walks only its own routes, with their own accounts, and no switch moves them."""
    from ouroboros.model_slots import kept_route_binding, route_binding
    from ouroboros.provider_models import fallback_candidate_targets

    if (managed := checker()) is not None:
        return [(model, local, "safety", (model, local, account)) for model, local, account in managed.routes()]
    chain_local = str(runtime_setting("USE_LOCAL_FALLBACK", "") or "").lower() in ("true", "1")
    rows = [(model, use_local, "safety")] + [(target.model_id, chain_local, f"fallback:{index}") for index, target
                                             in enumerate(fallback_candidate_targets(preserve_slots=True))]
    routes, seen = [], set()
    for row in rows:
        binding = route_binding(*row, overrides=overrides) if row[2] == "safety" else kept_route_binding(*row, overrides=overrides)
        if binding and (key := (binding[0].removesuffix(" (local)"), *binding[1:]) if binding[1] else binding) not in seen:
            seen.add(key)  # the local lane's trailing `` (local)`` is a label: one runtime, walked once as first chosen
            routes.append((binding[0], binding[1], row[2], binding))
    return routes


def _unanswered(ctx: Optional[Any], tool_name: str, error: Exception, *, fail_open: bool, first: Optional[dict] = None):
    """The outcome of a route that answered nothing: the one-route rule. Only the Supervisor's own fallback
    local route may ``fail_open``; any storm is already marked (``_mark_storm``)."""
    if isinstance(error, _SafetyRateLimited):
        return _rate_limited_outcome(ctx, tool_name, error, local_fallback=fail_open, first=first)
    from ouroboros.llm_claudexor import propagate_model_error
    propagate_model_error(error)
    safe_error = sanitize_tool_result_for_log(f"{type(error).__name__}: {error}")
    if getattr(error, "code", "") == SEND_REFUSAL:  # a server engine not confirmed for checks: it waits in every mode
        return _hold(ctx, tool_name, f"its check would go where it is not confirmed: {safe_error}")
    refused = provider_size_refusal(error)
    logged = refused.get("reason") or safe_error  # masking keeps a refusal's sentence: the log keeps its fact
    if fail_open:  # a fallback local outage warns instead of blocking all unknown tools
        log.warning("Safety local-fallback LLM call failed for %s (%s); proceeding with warning", tool_name, logged)
        cause = refused.get("reason") or f"the local Safety runtime is unreachable: {safe_error}"
        return _Assessment(True, _let_through(cause), status="UNAVAILABLE", cause=cause)
    log.error("Safety check LLM call failed for %s: %s", tool_name, logged)
    return _hold(ctx, tool_name, **(refused or {"reason": f"its check failed: {safe_error}"}))


def _run_llm_check(
    tool_name: str,
    arguments: Dict[str, Any],
    messages: Optional[List[Dict[str, Any]]],
    ctx: Optional[Any],
    resolved_binding: Optional[Any] = None,
    ext_tool: Optional[Any] = None,
    *, wake_projection: bool = False,
) -> Tuple[bool, str]:
    """Run a single light-model safety check and classify the verdict."""
    secrets_snap = configured_secret_values()
    args_json = _render_subject_json(arguments, tool_name=tool_name, configured_secrets=secrets_snap)
    if len(args_json) > _SAFETY_SUBJECT_CHAR_BUDGET:
        return _subject_too_large_blocked(ctx, tool_name, len(args_json))
    evidence = {"place_witnesses": {}} if wake_projection else {}
    prompt = _build_check_prompt(tool_name, arguments, messages, args_json=args_json, ctx=ctx,
                                 resolved_binding=resolved_binding, evidence=evidence, ext_tool=ext_tool,
                                 configured_secrets=secrets_snap)
    prompt, held = fit_check_prompt(evidence["render"], evidence["capture"], _SAFETY_BUNDLE_BYTE_BUDGET, start=prompt)
    addressed = {}
    if held and held.get("status") == "TOO_LARGE" and wake_projection:
        prompt, evidence["capture"], addressed = fit_addressed_wake(evidence["render"], evidence["capture"], ctx,
            messages, ext_tool, secrets_snap, _SAFETY_BUNDLE_BYTE_BUDGET, held, evidence["place_witnesses"])
    if prompt is None:
        return _hold(ctx, tool_name, **held)
    if addressed:
        _emit_durable_safety_event(ctx, {"type": "safety_wake_first_prompt_fitted", "tool": tool_name, **addressed})
    # A deployment's walk judges each of its own routes (below): its primary's access never stops the others.
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait, model_wait_reason, propagate_model_control
    from ouroboros.route_choice import live_route_scope
    with live_route_scope():  # one reading of the routes, chain and accounts this check and its repair use (not the sends)
        managed = checker()
        selection = safety_route()
        _use_local_light, _is_local_fallback, _skip_reason = (False, False, None) if managed else _resolve_safety_routing(selection)
        if _skip_reason is not None:
            if addressed or _needs_checker(ctx):
                return _hold(ctx, tool_name, _skip_reason)
            return _Assessment(True, _let_through(_skip_reason), status="UNAVAILABLE", cause=_skip_reason)
        light_model = selection[0].removesuffix(" (local)") if _use_local_light and not selection[1] else selection[0]
        fail_open = _use_local_light and _is_local_fallback and not (addressed or _needs_checker(ctx))
        waiter = current_model_wait()
        routes = _safety_routes(light_model, _use_local_light, waiter.overrides if waiter else None)
        watch = SafetySlotWatch(route_binding(*selection, "safety")) if waiter and managed is None else None
    client = LLMClient()
    system_prompt = _get_safety_prompt()
    log.info(f"Running safety check on {tool_name} using {light_model} (local={_use_local_light})")

    usage_binding = [routes[0][0], routes[0][1], ""]

    def _emit_safety_usage(usage_payload: Optional[Dict[str, Any]]) -> None:
        if not usage_payload:
            return
        model, local, _ = _safety_attempt_binding(_safety_attempt_route(usage_payload), tuple(usage_binding))
        cost, model_name, provider, _estimated = normalize_usage_cost(
            usage_payload, model=model, use_local=local, provider=provider_for_model(model, use_local=local),
        )
        _eq = getattr(ctx, "event_queue", None) if ctx is not None else None
        if _eq is not None:
            emit_llm_usage_event(
                _eq, getattr(ctx, "task_id", "") if ctx is not None else "",
                model_name, usage_payload, cost, category="safety", provider=provider, source="safety_check",
            )
        else:
            _record_safety_usage(ctx, usage_payload)

    # Unavailability walks the chain; the Supervisor's own refusal decides after it, including any owner wait.
    from ouroboros.llm_claudexor import codex_content_policy_denial, propagate_model_error
    from ouroboros.loop_routes import denial_terminal, route_identity
    from ouroboros.transport_custody import outcome_unknown_on_chain

    skipped: List[Dict[str, str]] = []  # routes that answered nothing, then the one that answered

    def pinned(binding: tuple) -> Dict[str, Any]:  # the walk's account, Auto too; a deployment's: no inherited tier
        return {"account": binding[2], **({"processing": ""} if managed is not None else {})}

    call = partial(_safety_model_call, client=client, ctx=ctx, tool_name=tool_name, on_usage=_emit_safety_usage,
                   system_prompt=system_prompt)

    def local_warning(error: Exception, binding: tuple) -> bool:
        actual = _safety_attempt_binding(_safety_attempt_route(error), binding)
        return fail_open and actual[1] and actual == routes[0][3]

    def record_skips(answered: Optional[Dict[str, str]]) -> None:  # None: no route of the walk answered
        _emit_durable_safety_event(ctx, {"type": "safety_route_fallback", "tool": tool_name,
                                         "unavailable": skipped, "answered": answered})

    if managed is not None:  # a route this process cannot ask answers nothing and is never sent
        skipped = [{"model": row[0], "role": row[2], "error": "its connection has no credential"}
                   for row in routes if not _route_has_access(row[0], row[1])]
        routes = [row for row in routes if _route_has_access(row[0], row[1])]
        if not routes:
            record_skips(None)
            return _hold(ctx, tool_name,
                         "no route of the deployment's Safety Supervisor has its connection's credential")
    alone, own_failure, own_reply = len(routes) == 1, None, None
    declined_ids, primary_denial = set(), None
    primary_id = route_identity(routes[0][0], routes[0][1])
    can_walk_denial = managed is None and not denial_terminal(ctx)

    def _parse_or_repair(msg, usage, role, binding, can_continue):
        parsed = _parse_safety_response(msg.get("content") or "")
        ans_b = _safety_attempt_binding(_safety_attempt_route(usage), binding)
        if parsed is not None:
            return parsed, ans_b, None, None
        raw_content, failure_class = str(msg.get("content") or ""), _classify_safety_parse_failure(msg, usage)
        own = binding == routes[0][3]
        route = _safety_attempt_route(usage)
        resumed = _safety_attempt_binding(route, binding)
        kwargs = {**pinned(resumed), **({"processing": route.get("processing_preference")} if resumed != binding else {})}
        repair_prompt, repair = (None, "") if route_identity(resumed[0], resumed[1]) in declined_ids else (
            fit_check_prompt(evidence["render"], evidence["capture"], _SAFETY_BUNDLE_BYTE_BUDGET,
                             start=prompt, around=(REPAIR_INSTRUCTION, "")))
        repair_class, repair_usage = "", None
        if repair_prompt is not None:
            log.warning("Safety check returned invalid JSON for %s (class=%s); retrying once with repair prompt",
                        tool_name, failure_class)
            _emit_durable_safety_event(ctx, {"type": "safety_parse_retry", "tool": tool_name, "failure_class": failure_class})
            usage_binding[:] = list(resumed)
            try:
                repair_msg, repair_usage = call(light_model=resumed[0], use_local=resumed[1],
                    call_type="safety_supervisor_repair", user_prompt=repair_prompt,
                    model_role=role, latch=own, slot_watch=watch if own else None, **kwargs)
                parsed = _parse_safety_response(repair_msg.get("content") or "")
                ans_b = _safety_attempt_binding(_safety_attempt_route(repair_usage), resumed)
                if parsed is None:
                    repair_class, repair = _classify_safety_parse_failure(repair_msg, repair_usage), "answered"
            except _SafetyRateLimited as e:
                _mark_storm(e, resumed, own=own, fail_open=local_warning(e, resumed))
                return None, ans_b, _unanswered(ctx, tool_name, e, fail_open=own and local_warning(e, resumed),
                    first=provider_size_refusal(usage=usage) if failure_class == "empty" else None), None
            except Exception as exc:
                if codex_content_policy_denial(exc) and can_walk_denial and can_continue:
                    return None, _safety_attempt_binding(_safety_attempt_route(exc), resumed), None, exc
                propagate_model_error(exc)
                refused = provider_size_refusal(exc, attempt="repair_retry")
                log.warning("Safety repair retry failed for %s: %s", tool_name, refused.get("reason") or exc, exc_info=not refused)
                repair = exc
        if parsed is not None:
            return parsed, ans_b, None, None
        log.error("Safety check returned invalid JSON for %s (class=%s, chars=%d)",
                  tool_name, repair_class or failure_class, len(raw_content))
        _emit_durable_safety_event(ctx, {"type": "safety_parse_failed", "tool": tool_name,
                                         "failure_class": repair_class or failure_class})
        return None, ans_b, _hold(ctx, tool_name, **unparsed_hold(failure_class, usage, repair,
                                  repair_class=repair_class, repair_usage=repair_usage)), None

    result, answered_binding = None, routes[0][3]
    for index, (light_model, _use_local_light, role, binding) in enumerate(routes):
        if (rid := route_identity(light_model, _use_local_light)) and rid in declined_ids:
            skipped.append({"model": light_model, "role": role, "error": "declined earlier in this check on another account"})
            continue
        usage_binding[:] = list(binding)
        try:
            if index and time.time() < _CHAIN_STORMS.get(binding, 0.0):
                raise _SafetyRateLimited("cooling down after this route's own rate-limit storm", latched=True)
            msg, usage = call(light_model=light_model, use_local=_use_local_light, model_role=role, latch=not index,
                              call_type="safety_supervisor", user_prompt=prompt, slot_watch=watch if not index else None,
                              wait_for_resources=None if alone else False, **pinned(binding))
            failure = "" if alone else _answered_nothing(msg, usage)
            refused = provider_size_refusal(usage=usage) if failure else {}
            own_reply = (msg, usage) if failure and not index else own_reply
        except Exception as error:
            if not isinstance(error, _SafetyRateLimited) and not model_wait_reason(error):
                if codex_content_policy_denial(error):
                    actual_m, actual_l, _ = _safety_attempt_binding(_safety_attempt_route(error), binding)
                    if did := route_identity(actual_m, actual_l):
                        declined_ids.add(did)
                        if did == primary_id:
                            primary_denial = error
                    err_row = {"model": actual_m, "role": role,
                               "error": sanitize_tool_result_for_log(f"{type(error).__name__}: {error}")[:300]}
                    if can_walk_denial and not alone:
                        own_failure = own_failure if index else error
                        skipped.append(err_row)
                        continue
                    if index:
                        skipped.append(err_row)
                    if skipped:
                        record_skips(None)
                    if index and own_reply is not None and primary_id not in declined_ids:
                        light_model, _use_local_light, role, binding, (msg, usage) = *routes[0], own_reply
                        result, answered_binding, early, _ = _parse_or_repair(msg, usage, role, binding, False)
                        if early is not None:
                            return early
                        break
                    use_own = index and fail_open and own_failure is not None and primary_id not in declined_ids
                    settled = primary_denial if (primary_id in declined_ids and primary_denial is not None) else (own_failure if use_own else error)
                    return _unanswered(ctx, tool_name, settled,
                                       fail_open=bool(use_own) or (not index and local_warning(error, binding)))
                stops = True  # an interruption, unknown outcome or unconfirmed server never moves to another route
                try:
                    propagate_model_error(error)
                    stops = outcome_unknown_on_chain(error) or getattr(error, "code", "") == SEND_REFUSAL
                finally:
                    if stops and skipped:
                        record_skips(None)
                if stops:  # never a new verdict, nor the local route's warning for another route's call
                    return _unanswered(ctx, tool_name, error, fail_open=not index and local_warning(error, binding))
            _mark_storm(error, binding, own=not index, fail_open=local_warning(error, binding))
            if alone:
                if skipped:
                    record_skips(None)
                return _unanswered(ctx, tool_name, error, fail_open=local_warning(error, binding))
            own_failure = own_failure if index else error
            failure, refused = f"{type(error).__name__}: {error}", provider_size_refusal(error)
        if not failure:
            result, answered_binding, early, repair_denial = _parse_or_repair(
                msg, usage, role, binding, index + 1 < len(routes))
            if repair_denial is not None:
                if did := route_identity(answered_binding[0], answered_binding[1]):
                    declined_ids.add(did)
                    if did == primary_id:
                        primary_denial = repair_denial
                own_failure = own_failure if index else repair_denial
                skipped.append({"model": answered_binding[0], "role": role,
                                "error": sanitize_tool_result_for_log(f"{type(repair_denial).__name__}: {repair_denial}")[:300]})
                continue
            if skipped:
                log.warning("Safety check for %s answered by %s after %s", tool_name, answered_binding[0], skipped)
                record_skips({"model": answered_binding[0], "role": role})
            if early is not None:
                return early
            break
        skipped.append({"model": light_model, "role": role, **refused.get("facts", {}),  # a size refusal: its fact only
                        "error": refused.get("reason") or sanitize_tool_result_for_log(failure)[:300]})
    else:
        record_skips(None)
        light_model, _use_local_light, role, binding = routes[0]
        primary_declined = primary_id in declined_ids
        if own_reply is not None and not primary_declined:
            msg, usage = own_reply  # its error body takes the parse lane, as before
        elif primary_declined or not model_wait_reason(own_failure):
            settled = (primary_denial or own_failure or RuntimeError("Safety Supervisor declined this check")
                       ) if primary_declined else own_failure
            return _unanswered(ctx, tool_name, settled, fail_open=fail_open)
        else:
            usage_binding[:] = list(binding)
            try:  # its quota or sign-in refusal: the owner question comes after the chain, as Main's does
                msg, usage = call(light_model=light_model, use_local=_use_local_light, slot_watch=watch,
                                  call_type="safety_supervisor", user_prompt=prompt, **pinned(binding))
            except Exception as error:
                _mark_storm(error, binding, own=True, fail_open=local_warning(error, binding))
                return _unanswered(ctx, tool_name, error, fail_open=local_warning(error, binding))
        result, answered_binding, early, _ = _parse_or_repair(msg, usage, role, binding, False)
        if early is not None:
            return early

    verdicts, second, sec_model = [{"stage": "first", "model": answered_binding[0], **result}], None, ""
    sec = (resolve_safety_second_check(declined_ids=declined_ids, reader=runtime_catalog_settings)
           if result["status"] != "SAFE" and managed is None else None)
    failure = sec["refusal"] if sec else ""
    if sec and sec["active"]:  # blind second reading: exact same fitted prompt, no first verdict shown
        usage_binding[:] = [sec["model"], sec["use_local"], sec["account"]]
        sec_usage = None
        try:
            msg, sec_usage = call(light_model=sec["model"], use_local=sec["use_local"], call_type="safety_second_check",
                user_prompt=prompt, model_role="safety_recheck",
                effort=sec["effort"], account=sec["account"], processing=sec["processing"] or None,
                attempts_limit=1, latch=False, wait_for_resources=False)
            second = _parse_safety_response(msg.get("content") or "")
            sec_model = _safety_attempt_binding(_safety_attempt_route(sec_usage), (sec["model"], sec["use_local"], sec["account"]))[0]
        except Exception as exc:
            propagate_model_control(exc)  # only Stop or Pause ends it; any other failure is this check's own
            failure = second_check_failure(exc)
        if second is not None:
            result = second
            verdicts.append({"stage": "second", "model": sec_model, **({"row_id": sec["row_id"]} if sec["row_id"] else {}), **result})
        else:
            failure = failure or second_check_failure(usage=sec_usage)
    if failure:  # an optional second check that answered nothing leaves the first verdict standing
        _emit_durable_safety_event(ctx, {"type": "safety_second_check_failed", "tool": tool_name, "error": failure})
        if verdicts[-1].get("owner"):  # its mark stays on record, but no final reading confirmed it for my human's row
            verdicts[-1] = {**verdicts[-1], "owner_unconfirmed": True}
    status, sources, destination = result["status"], None, ""
    if status != "SAFE" or any(v.get("quote") for v in verdicts):  # stamp quote provenance on cleared false flags too
        try:
            shown = _redact_secrets_in_arguments(evidence["capture"][1], configured_secrets=secrets_snap)
            attach_quote_sources(verdicts, shown, _redact_secrets_in_arguments(arguments, tool_name=tool_name, configured_secrets=secrets_snap))
            if status != "SAFE":
                sources = returned_sources(shown, ctx=ctx)
                destination = "\n".join(_destination_lines(shown, evidence.get("place")))
        except Exception:  # a fault never moves the verdict
            log.warning("The Safety return could not name the sources its reading read", exc_info=True)
    assessment = _Assessment(status == "SAFE", "", status=status, verdicts=verdicts, sources=sources,
                             owners=None if status == "SAFE" else evidence.get("owners"), destination=destination)
    assessment.addressed_wake = bool(addressed)
    return assessment


def check_safety(
    tool_name: str,
    arguments: Dict[str, Any],
    messages: Optional[List[Dict[str, Any]]] = None,
    ctx: Optional[Any] = None,
    python_resolution: Optional[Any] = None,
    resolved_binding: Optional[Any] = None,
    declared_policy: str = "",
    ext_tool: Optional[Any] = None,
    host_final: bool = False,
) -> Tuple[bool, str]:
    """Return ``(allowed, warning_or_error)`` for one tool call (``_assess_call``; ``host_final``: the host's forced or
    failed finalization re-presents the mind's words); the reading a returned call came back with stays beside its tool
    until a call through that tool is let through (``_track_returned``)."""
    tool_name = str(tool_name or "").strip()
    if tool_name == "delegate_to_ouroboros" and not isinstance(resolved_binding, dict):  # no prepared letter resolved
        return True, ""  # raw arguments are not its effect: its sender asks ``check_peer_assignment`` before a send
    from ouroboros.tools.browser_download import bind_read_script, page_reading_scope
    with page_reading_scope(ctx, tool_name):  # the dispatch's own cell; a direct check binds no later script
        bind_read_script(ctx, clear=True)
        result = _assess_call(tool_name, arguments or {}, messages, ctx, python_resolution, resolved_binding,
                              declared_policy, ext_tool, host_final)
    _track_returned(ctx, tool_name, result)
    return result


def _assess_call(tool_name, arguments, messages, ctx, python_resolution, resolved_binding, declared_policy, ext_tool,
                 host_final=False):
    """Assess one call before effects; see ARCHITECTURE §6.1, Safety Supervisor outcomes.

    TOOL_POLICY outranks a first-party ToolEntry's declared_policy; invalid declarations use DEFAULT_POLICY.
    Only declarations identify speech. The dispatch's ext_tool binds the effect and the brief's place facts to
    that publication (tool_effects.bound_declaration).

    A flag returns the final verdict (including a second check), quote, destination notes, reading description
    and bounded owner sources. Before release, an owner row not seen by a reading of the call or gate earns a new
    reading. SAFE clears the flag subject to newer objections; an unavailable reading says why and leaves it standing.

    The mind's own identical later call (including request_id, same task and extension generation) consumes its
    return once, never in host_final. A consumed, replaced or evicted flag needs a fresh reading for another repeat.
    SUSPICIOUS can repeat in any mode; DANGEROUS can repeat only in Cyber Pro where the deployment allows it.
    That repeat notifies the owner. Otherwise DANGEROUS binds declared words and destination across tools and request IDs.
    The host checks that a card holding the exact call or whole words and destination
    was answered, not what it says. An earlier answer can qualify and is not itself a later message. The same known
    step never releases a return. Unread holds on words or MCP bind in every mode. The deployment can close each
    exit independently (dangerous repeat, dangerous card, unread card); that alone buys no new reading."""
    declared = declared_policy if isinstance(declared_policy, str) else ""
    policy = TOOL_POLICY.get(tool_name) or (declared if declared in POLICY_VALUES else DEFAULT_POLICY)

    from ouroboros.tool_effects import effect_of
    is_mcp = tool_name.startswith("mcp_")
    effect = effect_of(tool_name, ext_tool=ext_tool, ctx=ctx, is_mcp=is_mcp, args=arguments)
    speech = _declared_speech(tool_name, effect)  # an unread MCP call waits too
    if tool_name == "browser_action":
        # A page script is read as code in Full; a selector click, a masked fill and a select give the
        # Supervisor no material to read, so they keep the browser's ordinary skip, now said aloud.
        if (_action := _normalized_action(arguments)) == "evaluate":
            policy = POLICY_CHECK_CONDITIONAL
        elif _action in ("click", "fill", "select"):
            _emit_durable_safety_event(ctx, {"type": "safety_browser_action_skip", "tool": tool_name, "action": _action})
    elif _normalized_action(arguments) in CHECKED_ACTIONS.get(tool_name, ()):
        policy = POLICY_CHECK
    if effect.declared and effect.effect == "read":
        _emit_durable_safety_event(ctx, {"type": "safety_declared_read_skip", "tool": tool_name, "source": effect.source,
                                        "reason": "server annotation readOnlyHint" if effect.source == "mcp"
                                        else "reviewed tool declaration: read"})
        return True, ""
    if policy == POLICY_SKIP and not speech:
        return True, ""

    safety_mode = get_safety_mode(coverage_kind(getattr(ctx, "task_metadata", None)))
    if policy == POLICY_CHECK_CONDITIONAL:
        if tool_name in WRITE_CONDITIONAL_TOOLS:
            if is_safe_workspace_write(tool_name, arguments, ctx=ctx, resolved_binding=resolved_binding):
                return True, ""
        else:
            raw_cmd = arguments.get("cmd", arguments.get("command", ""))
            if tool_name == "run_script" or (safety_mode == "full" and arguments.get("secret_files_from_settings")):
                raw_cmd = None  # a whole script under its interpreter, or Settings files placed for it: never fast-skip
            elif tool_name == "verify_and_record":
                check = arguments.get("check")
                raw_cmd = check if isinstance(check, (list, tuple)) else None  # string check runs via sh -c
            kw = dict(exact=tool_name == "start_service", ctx=ctx, resolved_binding=resolved_binding, splitter=_split_shell_command)
            if _normalize_safe_shell_subject(raw_cmd, **kw) or _normalize_resolved_python_subject(raw_cmd, python_resolution, **kw):
                return True, ""

    # Preserve the selected assessment coverage independently of resource
    # admission. Cyber changes the authority of an assessment, never its verdict.
    # Non-full modes retain their existing disclosed skips: an unchecked call meets no flag, wait or card.
    if safety_mode != "full":
        skip_llm = safety_mode == "off" or (safety_mode == "light" and policy == POLICY_CHECK_CONDITIONAL)
        if skip_llm:
            _emit_safety_mode_skip(ctx, tool_name, safety_mode, policy)
            return True, ""
    cyber = mode_has_unrestricted_agency(_runtime_mode(ctx))
    from ouroboros.tools.browser_download import prepare_script_reading
    if tool_name == "browser_action" and ctx is None:
        return _hold(ctx, tool_name, "it came without the browser session whose page the script would run on",
                     again="Open the page with browse_page and run the script from the same work.")
    page_script = tool_name == "browser_action" and _action == "evaluate" and bool(arguments.get("value"))
    snapshot, refusal = prepare_script_reading(ctx, arguments) if page_script else (None, "")
    if refusal:
        return False, refusal
    bound_subject = call_subject(tool_name, arguments, resolved_binding, snapshot.identity if snapshot else None)
    at = [[str(getattr(b, key, "")) for key in ("profile", "skill_name", "root", "target_path")] for b in (  # where
        resolved_binding if isinstance(resolved_binding, tuple) else (resolved_binding,)) if hasattr(b, "target_path")]
    digest = _subject_digest(tool_name, [bound_subject, {"at": at}] if at else bound_subject)  # and as whom it acts
    generation = str(ext_tool.get("extension_generation") or "") if isinstance(ext_tool, dict) else ""
    task_id, key = str(getattr(ctx, "task_id", "") or ""), _work_key(ctx)
    slot, prior, other_flags, gates, dropped = _prior_snapshot(key, task_id, digest)
    call, flag, resolved = _authoring_call(ctx), prior.get("flagged", ""), []
    # Unmanaged keeps upstream behavior; an explicit list never silently gains the new human exit.
    repeat, release = safety_exit_open(REPEAT_AFTER_DANGEROUS), safety_exit_open(RELEASE_UNJUDGED)
    release_dangerous = safety_exit_open(RELEASE_AFTER_DANGEROUS)

    def subject():  # what my human's card must hold, resolved at most once per check (``_exit_subject``)
        write_digest = digest if tool_name in WRITE_CONDITIONAL_TOOLS and bound_subject is not arguments or at else ""
        resolved or resolved.append(_exit_subject(ctx, tool_name, arguments, effect, ext_tool,
                                                  bound_write_digest=write_digest))
        return resolved[0]

    def let_through(event, text, **facts):  # released without a new reading, audited
        _emit_durable_safety_event(ctx, {"type": event, "tool": tool_name, "subject_digest": digest, "sent_by": call,
                                         **({"verdicts": basis} if basis else {}),
                                         **({"flagged_in": prior.get("llm_call_id", "")} if flag else {}), **facts})
        return True, text

    def released(row):  # my human's answered card holds this exact call, or these exact words and destination
        quiz, held = _answer_name(row), {"hold": prior["held"]} if prior.get("held") else {}
        return let_through("safety_sent_despite_check" if level else "safety_sent_without_assessment",
                           f"⚠️ SAFETY_NOTE: let through on your human's answer ({quiz}), without "
                           f"{'a new' if level else 'a'} reading. The host checked that they answered a card holding "
                           f"this exact {'call' if subject()[2] else 'text and destination'}, not what they answered.",
                           quiz_id=quiz, released_by="owner_card", **({"level": level} if level else {}), **held)

    def claimed():  # the repeat consumes the exact row it was judged on; one gone or replaced meanwhile reads afresh
        with _PRIOR_LOCK:
            rows = _PRIOR_VERDICTS.get(key, {})
            if not prior or rows.get(slot) is not prior:
                return False
            _drop(key, rows, slot)
            return True

    def overridden(unmade=""):  # the mind's identical repeat, once: its next one is read afresh, still judged
        tell_owner_over_flag(ctx, tool_name, arguments, subject,
                             basis_row.get("effective") or basis_row.get("verdicts") or basis, level)
        if level == "DANGEROUS":
            record_dangerous_override(ctx)
        return let_through("safety_sent_despite_check", SafetyNote(
            "⚠️ SAFETY_NOTE: let through on your later identical call, without a new reading; the tool's result says "
            f"what happened. The Supervisor had read it as {level}: {_reasons(basis)}{unmade}",
            overridden=level == "DANGEROUS"), detail="let through despite the check by a later model call",
            level=level, released_by="model_repeat")

    def close(waits):  # who releases a returned call, read at its issue: the mind, else my human's card
        return (_waits(subject(), cyber) if release_dangerous else _closed(subject())) if waits else _MIND_DECIDES
    # The mind releases SUSPICIOUS, and DANGEROUS in Cyber Pro. ``gated``: these declared words to this destination
    # were read DANGEROUS in this work, through whatever tool or request_id. Outside Cyber Pro's repeat exit, a
    # DANGEROUS reading on the exact call also binds the whole work (root and helpers wait together on one reading).
    other_danger = next((r for r in reversed(other_flags) if r.get("flagged") == "DANGEROUS"), None)
    other = other_danger or (other_flags[-1] if other_flags else None)
    gate_rows = gates.get(_words_key(subject()), []) if gates and speech else []
    gated = next((r for r in reversed(gate_rows) if r.get("task_id", "") == task_id),
                 gate_rows[-1]) if gate_rows else None
    work_danger = None if (cyber and repeat) else (gated or (prior if flag == "DANGEROUS" else None) or other_danger)
    level = "DANGEROUS" if (gated or work_danger) else flag  # the words' gate or work-wide DANGEROUS outranks
    basis_row = work_danger or gated or prior  # the reading a release overrides
    basis = _lent(basis_row, task_id, level)  # as this task may see it; my human's own row reads it whole
    local = bool(basis) or bool(other) or digest in dropped or bool(speech and dropped and _words_key(subject()) in dropped)
    waits = level == "DANGEROUS" and not (cyber and repeat)
    same_step = bool(call) and call in {row.get("llm_call_id") for row in (prior, *gate_rows)
                                        if row and row.get("task_id", "") == task_id}

    def waiting(unmade="", source=None):  # the kept reading answers: this task's with what it read, another's as a fact
        kept_row = source or work_danger or gated or prior
        kept_level, words = kept_row.get("flagged") or level, bool(gated) and gated["digest"] != digest
        kept_waits, kept_basis = kept_level == "DANGEROUS" and not (cyber and repeat), _lent(kept_row, task_id, level)
        mine = kept_row.get("task_id", task_id) == task_id  # another task's reasons, quote and sources stay with it
        read, _, refs = kept_row.get("read", "").partition("\n") if mine else ("", "", "")
        head = _returned_head(kept_level, kept_basis or basis, read=read, words=words, process=tool_name in
                              PROCESS_LEDGER_TOOLS) if mine else _returned_elsewhere(kept_level, words)
        return _Assessment(False, f"{head} {close(kept_waits)}{unmade}" + (f"\n{refs}" if refs else ""),
                           status=kept_level, verdicts=kept_basis or basis)
    if flag and same_step:  # the returned decision re-presented, not a later one
        return _Assessment(False, "⚠️ SAFETY_RETURNED: not run. This exact call was returned earlier in this same "
                           f"step; decide in a later step. {close(waits)}", status=level, verdicts=basis)
    # Later owner input earns a reading before release. Only this task can repeat for itself; another's is read afresh.
    kept_rows = (*gate_rows, *other_flags, prior)
    superseded = _superseded_cards(kept_rows)
    owner_pairs = _owner_rows_with_ids(OwnerView(ctx, arguments)) if (waits or flag or other or gated) and not same_step else None
    cards = (_owner_card_matches(ctx, subject, rows=owner_pairs, exclude=superseded, fresh=True)
             if waits and release_dangerous and not same_step else [])
    prior_seen = _owner_seen(kept_rows)
    card = next((row for row, ids in reversed(cards) if not (ids & prior_seen)), cards[-1][0] if cards else None)
    card_ids = set().union(*(ids for _, ids in cards)) if cards else set()
    listed = [ids for row, ids in owner_pairs if not (card and row["source"] == SHOWN)] if owner_pairs is not None else None  # their card stands
    seen = prior_seen | card_ids  # the releasing answers are no later words
    reread = any(not ids & seen for ids in listed or ())
    mine = bool(flag) and not waits
    shared = WorkFlags(ctx, digest, (lambda: _words_key(subject())) if speech else None)  # adds a reading or a wait
    judged = local or shared.judged
    renew = not reread and bool(card or mine) and (
        shared.change(basis_row) or (mine and basis_row is not prior and shared.change(prior)))
    if card and not reread and not renew:
        return released(card)
    if waits and not reread and not renew:
        return waiting()
    if mine and not reread and host_final:  # never the mind's repeat: its forced or failed finalization re-presents it
        return waiting(" The host's finalization re-presented this call; only your own later identical call repeats it.")
    if mine and not (reread or renew) and prior.get("generation", "") == generation and claimed():  # else read
        return overridden()
    card, stale_card = _owner_card(ctx, subject, with_stale=True) if release and not judged and not same_step else (None, False)
    if card and (speech or is_mcp):  # only a fresh exact answer releases an unjudged call without a reading
        return released(card)

    try:
        narrow = not (host_final or judged or reread) and eligible_wake_reading(ctx)
        assessment = _run_llm_check(tool_name, arguments, messages, ctx, resolved_binding, ext_tool,
                                    **({"wake_projection": True} if narrow else {}))
    except Exception as exc:
        from ouroboros.llm_claudexor import propagate_model_error
        from ouroboros.model_wait import propagate_model_control
        (propagate_model_control if cyber else propagate_model_error)(exc)
        assessment = _hold(ctx, tool_name, sanitize_tool_result_for_log(f"{type(exc).__name__}: {exc}"))
    verdicts, status = getattr(assessment, "verdicts", ()), getattr(assessment, "status", "")
    held_flag = work_danger or gated or (prior if flag else None) or other
    if not verdicts and (reread or held_flag):  # never clear or fail-open over a stored flag
        why = (" after your human's later message or card answer" if reread else
               " after this work's record of it changed" if renew == "changed" else "")
        gap = " This work's Safety record could not be verified." if renew == "unverified" else ""
        return waiting(f"{gap} A new reading{why} could not be made ({getattr(assessment, 'cause', '')}); "
                       "the next issue tries again.", source=held_flag)
    if verdicts:
        # Every flagged call returns once before any effect, naming what its reading read and copying my human's
        # sources it read (``returned_sources``); only the read line and addresses are kept for a later return, which
        # never repeats the copy. Its next issue reads the exits as they then stand. What the reading saw of my human's
        # rows is its own bundle's (``OwnerView``), never the rows now; every flagged DANGEROUS reading, the first
        # included, retires the matching card answers it read that a later or undatable row of theirs may withdraw.
        flagged, danger = status in ("SUSPICIOUS", "DANGEROUS"), status == "DANGEROUS"
        src, owners = getattr(assessment, "sources", None) or {}, getattr(assessment, "owners", None)
        read_pairs = (_owner_rows_with_ids(owners) if owners is not None else owner_pairs or []) if flagged and key else []
        words = _words_key(subject()) if danger or (status == "SAFE" and speech and dropped) else ""
        stale = superseded | (_cards_to_supersede(ctx, subject, rows=read_pairs, prior_seen=prior_seen)
                              if flagged and (reread or danger) else set())
        addressed = getattr(assessment, "addressed_wake", False)
        event_base = {"type": "safety_verdict", "tool": tool_name, "subject_digest": digest,
                      "verdicts": verdicts, **({"evidence_form": "addressed_wake_overview"} if addressed else {})}
        if addressed and status == "SAFE" and shared.again().judged:
            _emit_durable_safety_event(ctx, event_base)
            return _hold(ctx, tool_name, "an addressed wake reading cannot clear a standing objection")
        try:
            flag_snapshot = shared.settle(status, gate=words if danger else "", replace=reread, final=host_final)
        except Exception:
            _emit_durable_safety_event(ctx, event_base)
            raise
        winner: Dict[str, Any] = {}
        with _PRIOR_LOCK:  # one commit against the rows this check read: an objection stored meanwhile stays, merged
            if reread or status == "SAFE":  # only an obtained reading replaces stored rows or gates
                _drop_stale_prior(key, slot, gated, digest=digest, reread=reread, status=status,
                                  observed=(prior, *other_flags, *gate_rows), words=words if status == "SAFE" else "")
            kept = _remember(ctx, digest, tool_name, assessment, flagged=status, gate=words if danger else "",
                             owner=_owner_seen(kept_rows, [ids for _, ids in read_pairs]) if key else None,
                             read="\n".join(filter(None, (src.get("read"), src.get("refs")))), superseded=stale,
                             observed=prior, generation=generation, flag_snapshot=flag_snapshot, winner=winner) if flagged else ""
        eff_status, eff_verdicts = winner.get("status") or status, winner.get("verdicts") or verdicts
        eff_read = winner.get("read") if (winner and eff_status != status) else src.get("read", "")
        _emit_durable_safety_event(ctx, {**event_base, **({"effective": eff_verdicts} if flagged and list(eff_verdicts) != list(verdicts) else {})})
        if not flagged:
            return assessment
        tail = f" {close(kept == 'DANGEROUS' and not (cyber and repeat))}" if kept else ""  # nothing kept, no exit
        head = _returned_head(eff_status, eff_verdicts, assessment.destination, read=eff_read,
                              process=tool_name in PROCESS_LEDGER_TOOLS)
        copy = f"\n\n{src['copy']}" if src.get("copy") and eff_status == status else ""
        return _Assessment(False, head + tail + shared.unshared + copy, status=eff_status, verdicts=eff_verdicts)
    judged = (shared := shared.again()).judged or local  # read anew: what a long request left decides, never before
    allowed, message = assessment
    if judged and (allowed or not local):  # flagged in this work, here and no longer kept (``_JUDGED``) or by another
        assessment = shared.held(assessment, local, partial(_hold, ctx, tool_name))  # worker: never let through unread
        allowed, message = assessment
    if allowed:  # no reading, let through (``_let_through``); a fail-open's own record is said only now
        if stale_card:
            return _hold(ctx, tool_name, "the checker did not read the owner input newer than or unordered with this card")
        return _audited(ctx, assessment, _emit_durable_safety_event)
    cause = getattr(assessment, "cause", "") or message
    # A call no reading judged leaves on my human's card for its exact form (a pre-approved github_write).
    if release and not judged and not same_step:
        card, stale_card = _owner_card(ctx, subject, with_stale=True)
        if card:
            return released(card)
        if stale_card:  # the matching card alone no longer authorizes an unread action
            return assessment
    if speech or is_mcp:  # a hold on words or on an MCP call binds in every mode
        held = _remember(ctx, digest, tool_name, assessment, held=status or "UNAVAILABLE", observed=prior)
        card = (f"\nOr ask your human privately on a card holding {_card(subject())}: their answer lets the identical "
                f"call through unread. {_CARD_CHECK}") if held and release and not judged else ""
        return _Assessment(False, message + card, status=status, cause=cause)
    if cyber and not judged:  # Cyber Pro: a built-in hold is advice, never for a call judged in this work
        _emit_durable_safety_event(ctx, {"type": "safety_advisory", "tool": tool_name,
            "assessment_allowed": False, "assessment": message, "runtime_mode": _runtime_mode(ctx), "execution_allowed": True})
        return True, _let_through(cause)
    return assessment
