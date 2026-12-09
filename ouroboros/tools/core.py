"""File/data tools plus code search and digest helpers."""

from __future__ import annotations

from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read, publish_no_effect

from ouroboros.tools.arg_feedback import (
    ABSENT, argument_refusal, ignored_argument_note, payload_item_feedback, with_argument_notes,
)

import copy
import json
import logging
import os
import pathlib
import re
import subprocess
import uuid
from typing import Dict, List

from ouroboros.artifacts import artifact_store_path_block_reason, copy_file_to_task_artifacts
from ouroboros.project_facts import filter_out_project_store as _filter_out_project_store  # noqa: F401
from ouroboros.project_facts import project_store_access_block as _project_store_access_block
from ouroboros.protected_artifacts import block_reason_for_path
from ouroboros.tools.registry import ToolContext, ToolEntry, active_repo_dir_for  # noqa: F401
from ouroboros.tool_access import (
    ResolvedResourceBinding,
    build_resolved_resource_binding,  # noqa: F401
    canonical_data_root,
    decide_tool_access,  # noqa: F401
    active_tool_profile,  # noqa: F401
    normalize_root,  # noqa: F401
    normalize_runtime_data_path,  # noqa: F401
    UserFilesPathBlockedError,
    user_files_path_block_reason,
)
from ouroboros.utils import atomic_write_json, read_text, safe_relpath, utc_now_iso, write_text_atomic  # noqa: F401
from ouroboros.contracts.task_constraint import normalize_task_constraint, resolve_payload_path
from ouroboros.contracts.skill_payload_policy import (
    SKILL_PAYLOAD_ALL_BUCKETS,
    SKILL_PAYLOAD_CONTROL_DIRNAMES,
    SKILL_PAYLOAD_CONTROL_FILENAMES,
    SKILL_OWNER_STATE_FILENAMES,  # noqa: F401
    SkillPayloadPathError,
    SkillPayloadTarget,
    cross_skill_redirect_error,
    decide_payload_short_form,
    is_skill_control_plane_path as _policy_is_skill_control_plane_path,
    is_skill_owner_state_alias,
    is_skill_owner_state_target as _policy_is_skill_owner_state_target,  # noqa: F401
    is_skill_create_typo,
    resolve_skill_payload_target,
)
from ouroboros.tools.core_secret_paths import is_restricted_subagent_profile, peer_state_refusal  # noqa: F401
from ouroboros.tools.core_file_tools import (  # noqa: F401
    _ListingFailure,
    _MEMORY_AT_DRIVE_MEMORY,
    _SKILL_OWNER_STATE_FILENAMES,
    _access_or_block,
    _coerce_line_window,
    _coerce_start_char,
    _data_list,
    _data_read,
    _direct_resource_binding,
    _is_cognitive_data_path,
    _is_skill_owner_state_target,
    _list_dir,
    _list_files,
    _list_user_files_dir,
    _normalize_data_read_path,
    _profile_roots_hint,
    _read_file,
    _render_line_slice,
    _repo_list,
    _repo_read,
    _root_display_path,
    _runtime_data_read_check,
)
from ouroboros.delegate_reply import REPLY_TO_SCHEMA, validate_reply_target
from ouroboros.tools.core_artifacts import (  # noqa: F401
    _MAX_DOCUMENT_FILE_BYTES,
    _MAX_PHOTO_FILE_BYTES,
    _MAX_VIDEO_FILE_BYTES,
    _detect_document_mime,
    _detect_image_mime,
    _detect_video_mime,
    _send_file,
    _send_photo,
    _send_video,
    LinkActionsValidationError,
    QuizValidationError,
    _MAX_LINK_ACTIONS,
    _MAX_QUIZ_OPTIONS,
    ESCALATE_TOOL_SCHEMA,
    _escalate,
    _send_links,
    validate_link_actions,
    validate_quiz_payload,
)
from ouroboros.tools.cards import SHOW_CARD_TOOL_SCHEMA, _show_card

log = logging.getLogger(__name__)


# Payload-local provenance sidecars are launcher/marketplace-owned, not
# skill-author-editable. Generic write/delete/upload paths must block them.
_SELF_AUTHORED_MARKER = ".self_authored.json"


def _binding_skill_control_plane_path(binding: ResolvedResourceBinding) -> bool:
    """Apply the existing payload-sidecar vocabulary to any physical source."""

    try:
        relative = binding.target_path.relative_to(binding.base_path)
    except ValueError:
        return False
    lowered = tuple(part.lower() for part in relative.parts)
    return bool(
        (lowered and lowered[-1] in SKILL_PAYLOAD_CONTROL_FILENAMES)
        or any(part in SKILL_PAYLOAD_CONTROL_DIRNAMES for part in lowered)
    )


def _skill_payload_parts(target: pathlib.Path, data_root: pathlib.Path) -> tuple[str, str, pathlib.Path] | None:
    """Return (bucket, skill, payload_root) for data/skills payload paths."""
    for candidate in (target, pathlib.Path(target).resolve(strict=False)):
        try:
            rel = candidate.relative_to(data_root)
        except (OSError, ValueError):
            continue
        parts = rel.parts
        if len(parts) < 3 or parts[0].lower() != "skills":
            continue
        bucket = parts[1]
        if bucket.lower() not in SKILL_PAYLOAD_ALL_BUCKETS:
            continue
        skill_name = parts[2]
        if not skill_name or skill_name in {".", ".."}:
            continue
        return bucket.lower(), skill_name, data_root / "skills" / bucket / skill_name
    return None


def _native_payload_mutation_block_reason(
    target: pathlib.Path, data_root: pathlib.Path,
) -> str:
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    if mode_has_unrestricted_agency(get_runtime_mode()):
        return ""
    payload = _skill_payload_parts(target, data_root)
    if payload is None:
        return ""
    bucket, _skill_name, payload_root = payload
    if bucket != "native":
        return ""
    if (payload_root / ".seed-origin").is_file():
        return (
            "launcher-seeded data/skills/native/<skill>/ payloads are "
            "read/review only; edit their seed via root=system_repo"
        )
    if not payload_root.is_dir():
        return (
            "data/skills/native/<skill>/ is not a user-managed payload yet; "
            "create new skills under data/skills/external/<skill>/"
        )
    return ""


def _data_skill_target(path: str, drive_root: pathlib.Path) -> SkillPayloadTarget | None:
    """Single resolver for an explicit data-plane skills/<bucket>/<skill>/... write target (None when
    the path is not inside a skill payload). SSOT for both _data_skill_path and the _data_write
    manifest-first typo guard, so the payload resolution is never duplicated."""
    try:
        return resolve_skill_payload_target(pathlib.Path(drive_root), path)
    except SkillPayloadPathError:
        return None


def _data_skill_path(path: str, drive_root: pathlib.Path) -> pathlib.Path | None:
    target = _data_skill_target(path, drive_root)
    return target.target_path if target is not None else None


def is_skill_control_plane_path(target: pathlib.Path, data_root: pathlib.Path) -> bool:
    """Return True for skill owner/provenance files blocked from generic writes."""
    return _policy_is_skill_control_plane_path(target, data_root)


def _is_workspace_executor_control_state_path(target: pathlib.Path, data_root: pathlib.Path) -> bool:
    try:
        rel_parts = pathlib.Path(target).resolve(strict=False).relative_to(
            pathlib.Path(data_root).resolve(strict=False)
        ).parts
    except (OSError, ValueError):
        return False
    lowered = [str(part).casefold() for part in rel_parts]
    return "state" in lowered and "workspace_executor_processes" in lowered


def _str_match_replace(
    text: str, old_str: str, new_str: str, display_path: str, error_tag: str
):
    """Shared exact, byte-level, single-occurrence replacement for both str-replace
    editors — the repo editor (``git._str_replace_editor``) and the data-plane editor
    (``_edit_text``) — so they give IDENTICAL match feedback (deferral 4). Returns
    ``(new_text, None)`` on a unique match, else ``(None, error_message)``: a miss
    carries the bounded edit-miss locator (plus the whole file when it is small),
    duplicates name positions. ``error_tag`` is the caller's error prefix (e.g.
    ``EDIT_TEXT_ERROR``)."""
    count = text.count(old_str)
    if count == 0:
        from ouroboros.tools.edit_ops import locate_edit_miss, whole_file_preview
        return None, (
            f"⚠️ {error_tag}: old_str not found in {display_path}.\n"
            f"{locate_edit_miss(text, old_str)}{whole_file_preview(text)}"
        )
    if count > 1:
        from ouroboros.tools.edit_ops import edit_source_line

        positions = []
        start = 0
        for _ in range(min(count, 5)):
            idx = text.index(old_str, start)
            positions.append(f"line {edit_source_line(text, idx)}")
            start = idx + 1
        return None, (
            f"⚠️ {error_tag}: old_str found {count} times in {display_path} "
            f"(must be unique). Occurrences at: {', '.join(positions)}. "
            f"Include more surrounding context in old_str to make it unique."
        )
    return text.replace(old_str, new_str, 1), None


def _check_data_shrink_guard(
    target: pathlib.Path, new_content: str, force: bool = False, *, recovery: str = ""
) -> "str | None":
    """Block likely accidental truncation of an EXISTING data-plane file on OVERWRITE,
    unless force=True (deferral 5). Mirrors the repo shrink-guard
    (``git._check_shrink_guard``) but WITHOUT the ``git ls-files`` tracking check — the
    data plane is not a git tree. Skips a non-existent target (a fresh create is any
    size) and appends (the caller only invokes this on overwrite). ``recovery``
    replaces the full-write next step; exact editors pass
    ``edit_ops.EXACT_EDIT_SHRINK_RECOVERY``. Never raises."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    if force or mode_has_unrestricted_agency(get_runtime_mode()):
        return None
    from ouroboros import work_domain  # a work file's previous bytes: the confined intake

    try:
        if not work_domain.exists(target):
            return None
        old_len = len(work_domain.read_text(target))
        new_len = len(new_content)
        if old_len > 0 and new_len < old_len * 0.7:
            pct = round(new_len / old_len * 100)
            return (
                f"⚠️ WRITE_BLOCKED: new content for '{target.name}' is {pct}% of original "
                f"({old_len} -> {new_len} chars). This looks like accidental truncation. "
                + (recovery or "Use edit_text for surgical edits, or pass force=true to confirm an "
                   "intentional rewrite.")
            )
    except Exception:
        return None
    return None


def _data_write(
    ctx: ToolContext,
    path: str,
    content: str,
    mode: str = "overwrite",
    bucket: str = "",
    skill_name: str = "",
    display_root: str = "runtime_data",
    force: bool = False,
    _resolved_binding: ResolvedResourceBinding | None = None,
) -> str:
    if (
        (_resolved_binding is None or _resolved_binding.root == "runtime_data")
        and (b := _project_store_access_block(_normalize_data_read_path(ctx, path)))
    ):
        return b
    # bucket+skill_name synthesize a payload-confined skill_repair constraint.
    short_form = None if _resolved_binding is not None else decide_payload_short_form(
        bucket=bucket, skill_name=skill_name, path_text=path,
        repo_dir=pathlib.Path(ctx.repo_dir), drive_root=pathlib.Path(ctx.drive_root),
    )
    if short_form is not None and short_form.error:
        return f"⚠️ DATA_WRITE_ERROR: {short_form.error}"
    synth = short_form.constraint if short_form is not None else None
    existing_tc = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    redirect_err = cross_skill_redirect_error(existing_tc, synth)
    if redirect_err:
        return f"⚠️ SKILL_REDIRECT_BLOCKED: {redirect_err}"
    # The task's selected resource wins over a synthesized short-form selector.
    if existing_tc and existing_tc.has_selected_skill:
        task_constraint = existing_tc
    else:
        task_constraint = synth or existing_tc
    write_path = _normalize_data_read_path(ctx, path)
    # Resolved skills payload target (None unless this is an explicit skills/<bucket>/<skill> path).
    # The manifest-first typo guard runs LATER, AFTER the owner-state/control-plane/content blocks, so
    # those security blocks take precedence over a missing-payload typo.
    _skill_target = None
    if _resolved_binding is not None:
        p = _resolved_binding.target_path
    elif task_constraint and task_constraint.has_selected_skill and task_constraint.payload_root:
        try:
            p = resolve_payload_path(pathlib.Path(ctx.drive_root), task_constraint, path)
        except ValueError as e:
            return f"⚠️ DATA_WRITE_ERROR: {e}"
    else:
        # Resolve the skills target on the NORMALIZED write_path (the exact path the write uses below)
        # so the manifest-first typo guard can never be skipped by a redundant drive-root / .tmp-data-*
        # prefix that _normalize_data_read_path would later strip into a real skills/<bucket>/<skill>.
        _skill_target = _data_skill_target(write_path, pathlib.Path(ctx.drive_root))
        explicit_skill_target = _skill_target.target_path if _skill_target is not None else None
        p = explicit_skill_target if explicit_skill_target is not None else ctx.drive_path(write_path)
    # Defense-in-depth: settings.json is owner-only. Use inode-aware matching
    # for symlinks/hardlinks/case-insensitive APFS/NTFS, with a fallback for
    # not-yet-existing case variants.
    from ouroboros import config as _cfg
    target_path = pathlib.Path(p)
    settings_path = pathlib.Path(_cfg.SETTINGS_PATH)
    data_root = (
        _resolved_binding.state_drive_root
        if _resolved_binding is not None
        else pathlib.Path(_cfg.DATA_DIR).resolve(strict=False)
    )
    ctx_data_root = pathlib.Path(ctx.drive_root).resolve(strict=False)
    if _resolved_binding is not None or (
            task_constraint and task_constraint.has_selected_skill and task_constraint.payload_root):
        lexical_target = pathlib.Path(p).resolve(strict=False)
    else:
        lexical_target = pathlib.Path(ctx.drive_root).resolve(strict=False) / safe_relpath(write_path)
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    cyber = mode_has_unrestricted_agency(_cfg.get_runtime_mode())
    native_block = (
        _native_payload_mutation_block_reason(lexical_target, data_root)
        or _native_payload_mutation_block_reason(target_path, data_root)
    )
    if native_block and not cyber:
        return f"⚠️ DATA_WRITE_BLOCKED: {native_block}."
    skill_owner_state_path = (
        _is_skill_owner_state_target(lexical_target, data_root)
        or _is_skill_owner_state_target(target_path, data_root)
        or is_skill_owner_state_alias(target_path, data_root)
    )
    if skill_owner_state_path and not cyber:
        return (
            "⚠️ DATA_WRITE_BLOCKED: skill review, enablement, grants, and "
            "marketplace provenance are owner/review controlled state. Edit "
            "the skill payload under data/skills/ and use skill_review, the "
            "Skills UI toggle, or the desktop launcher grant flow."
        )
    # Block marketplace/launcher sidecars for every data_write path, not only heal mode.
    if not cyber and (
        (_resolved_binding is not None and _binding_skill_control_plane_path(_resolved_binding))
        or is_skill_control_plane_path(lexical_target, data_root)
        or is_skill_control_plane_path(target_path, data_root)
    ):
        return (
            "⚠️ DATA_WRITE_BLOCKED: marketplace provenance and launcher "
            "seed markers (.clawhub.json, .ouroboroshub.json, "
            "SKILL.openclaw.md, .seed-origin) are owner/review controlled. "
            "Edit the payload's user-authored files instead and rerun skill_review."
        )
    if not cyber and (
        _is_workspace_executor_control_state_path(lexical_target, ctx_data_root)
        or _is_workspace_executor_control_state_path(target_path, ctx_data_root)
        or _is_workspace_executor_control_state_path(lexical_target, data_root)
        or _is_workspace_executor_control_state_path(target_path, data_root)
    ):
        return (
            "⚠️ DATA_WRITE_BLOCKED: workspace executor process records are "
            "owner/runtime control-plane state. Use process/service lifecycle "
            "tools instead of writing state/workspace_executor_processes directly."
        )
    if not cyber and (peer_state := peer_state_refusal(ctx, write=True)(lexical_target, target_path)):
        return peer_state
    matches = False
    try:
        if target_path.exists() and settings_path.exists():
            matches = target_path.samefile(settings_path)
    except OSError:
        matches = False
    if not matches:
        try:
            same_parent = target_path.parent.resolve() == settings_path.parent.resolve()
        except OSError:
            same_parent = False
        if same_parent and target_path.name.lower() == settings_path.name.lower():
            matches = True
    if matches and not cyber:
        return (
            "⚠️ DATA_WRITE_BLOCKED: settings.json is the canonical owner-edited file. Tool-level writes must route "
            "through /api/settings, declaring headers X-Ouroboros-Actor: ouroboros and X-Ouroboros-Task-Id: <your "
            "task id> (it applies key-by-key policy — OUROBOROS_RUNTIME_MODE is owner-only "
            "and dropped on POST; other keys flow through normally). To change "
            "owner-only values, stop the agent, edit ~/Ouroboros/data/settings.json "
            "directly, then restart."
        )
    # Manifest-first typo guard (SSOT with the bucket/skill_name short-form via is_skill_create_typo),
    # applied AFTER the owner-state / control-plane / content DATA_WRITE_BLOCKED guards above so those
    # take precedence: an explicit runtime_data write into a NON-existent skills/<bucket>/<skill>
    # payload is a typo unless it is the root manifest of a NEW external skill — never silently mkdir a
    # bogus payload from a misspelled name (resolution ran on the normalized write_path).
    if (
        _resolved_binding is not None
        and _resolved_binding.source in {"external", "clawhub", "ouroboroshub"}
        and not _resolved_binding.base_path.exists()
        and (
            _resolved_binding.source != "external"
            or is_skill_create_typo(
                payload_root=_resolved_binding.base_path,
                bucket="external",
                rel_within_payload=_resolved_binding.target_path.relative_to(
                    _resolved_binding.base_path
                ).as_posix(),
            )
        )
    ):
        return (
            f"⚠️ DATA_WRITE_ERROR: skill payload not found: "
            f"skills/{_resolved_binding.source}/{_resolved_binding.skill_name}. Use an existing skill; for a "
            "NEW skill write its manifest (SKILL.md/skill.json) at the payload root under "
            "bucket=external; this path looks like a typo into a missing payload."
        )
    if _skill_target is not None and is_skill_create_typo(
        payload_root=_skill_target.payload_root,
        bucket=_skill_target.bucket,
        rel_within_payload=_skill_target.rel_path,
    ):
        return (
            f"⚠️ DATA_WRITE_ERROR: skill payload not found: "
            f"skills/{_skill_target.bucket}/{_skill_target.skill}. Use an existing skill; for a "
            "NEW skill write its manifest (SKILL.md/skill.json) at the payload root under "
            "bucket=external; this path looks like a typo into a missing payload."
        )
    marker_payload = _skill_payload_parts(lexical_target, data_root) or _skill_payload_parts(target_path, data_root)
    should_mark_self_authored = False
    marker_path: pathlib.Path | None = None
    if (
        mode == "overwrite"
        # A genuine NEW external skill is self-authored even when reached via the bucket+skill_name
        # short-form (which synthesizes a skill_repair constraint, so the old `not skill_repair`
        # guard wrongly suppressed provenance on create). Require BOTH the manifest AND the payload
        # directory to be new (`not marker_payload[2].exists()`, evaluated before the mkdir below) so
        # writing a SKILL.md into an ALREADY-EXISTING external skill is never mis-marked self-authored.
        and marker_payload is not None
        and marker_payload[0] == "external"
        and pathlib.PurePosixPath(str(path or "")).name.lower() in {"skill.md", "skill.json"}
        and not target_path.exists()
        and not marker_payload[2].exists()
    ):
        marker_path = marker_payload[2] / _SELF_AUTHORED_MARKER
        should_mark_self_authored = not marker_path.exists()

    # X3 hash-bind: the ADMITTED repair task's payload writes CAS-check the
    # repair's own hash chain (covers overwrite AND append — an append drifts
    # the payload exactly like an overwrite). Foreign lanes pass through.
    _repair_cas_constraint = (
        task_constraint
        if task_constraint and task_constraint.has_selected_skill
        and (_resolved_binding is None or _resolved_binding.skill_name)
        and str(getattr(task_constraint, "skill_name", "") or "")
        else None
    )
    if _repair_cas_constraint is not None:
        from ouroboros.skill_repair_admission import repair_write_cas_error

        _cas = repair_write_cas_error(
            canonical_data_root(ctx), _repair_cas_constraint,
            task_id=str(getattr(ctx, "task_id", "") or ""),
            # The TASK's own constraint decides whether the binding is mandatory:
            # a short-form `bucket`+`skill_name` selector synthesizes the same
            # constraint shape for an ordinary payload edit, and that lane must
            # not need a repair admission.
            repair_task=bool(existing_tc and existing_tc.has_selected_skill))
        if _cas:
            return _cas
    from ouroboros import work_domain  # a payload in a work checkout is written as the work domain

    work = work_domain.is_work(p)
    if not work:
        p.parent.mkdir(parents=True, exist_ok=True)
    if mode == "overwrite":
        # Deferral 5: block likely-accidental truncation of an existing data-plane file
        # (e.g. settings.json, skill state) unless force=true. Append is exempt.
        if (shrink := _check_data_shrink_guard(p, content, force)):
            return shrink
        if work:
            work_domain.write_text(p, content)
        else:
            write_text_atomic(p, content)  # crash-safe full overwrite (G)
    elif work:
        work_domain.write_text(p, content, append=True)
    else:
        with p.open("a", encoding="utf-8") as f:
            f.write(content)  # append is intentionally NOT atomized
    if _repair_cas_constraint is not None:
        from ouroboros.skill_repair_admission import advance_repair_expected_hash

        advance_repair_expected_hash(
            canonical_data_root(ctx), _repair_cas_constraint,
            task_id=str(getattr(ctx, "task_id", "") or ""))
    if should_mark_self_authored and marker_path is not None:
        from ouroboros.skill_loader import compute_content_hash

        marker_payload[2].mkdir(parents=True, exist_ok=True)
        try:
            initial_hash = compute_content_hash(marker_payload[2])
        except Exception:
            initial_hash = ""
        marker_payload_data = {
            "schema_version": 1,
            "origin": "self_authored",
            "created_at": utc_now_iso(),
            "chat_id": int(getattr(ctx, "current_chat_id", 0) or 0),
            "task_id": str(getattr(ctx, "task_id", "") or ""),
            "created_by_tool": "data_write",
            "initial_content_hash": initial_hash,
        }
        atomic_write_json(marker_path, marker_payload_data, trailing_newline=True)
        state_marker_root = (
            _resolved_binding.state_drive_root
            if _resolved_binding is not None
            else pathlib.Path(ctx.drive_root)
        )
        state_marker = state_marker_root / "state" / "skills" / marker_payload[1] / "self_authored.json"
        state_marker.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(state_marker, marker_payload_data, trailing_newline=True)
    result = f"OK: wrote {mode} {_root_display_path(display_root, write_path)} ({len(content)} chars)"
    if _resolved_binding is not None:
        result += (
            f" (resolved_root={_resolved_binding.base_path}; "
            f"source={_resolved_binding.source})"
        )
    if short_form is not None and short_form.ignored_reason:
        result += f"\n⚠️ SKILL_SHORT_FORM_IGNORED: {short_form.ignored_reason}."
    return result


def _join_write_results(results: List[str], *, failed: bool | None = None) -> str:
    rendered = "\n".join(results) if results else "⚠️ TOOL_ARG_ERROR: files must contain {path, content} objects."
    if failed is None:
        failed = any(str(line).lstrip().startswith("⚠️") for result in results for line in str(result).splitlines())
    if failed:
        return "⚠️ WRITE_FILE_BATCH_PARTIAL_FAILURE: one or more writes failed.\n" + rendered
    return rendered


# Consumed item fields own both schema and pre-write validation. Extras remain
# schema-permitted: their value determines omission versus a typed refusal.
_WRITE_FILE_ITEM_PROPERTIES = {"path": {"type": "string"}, "content": {"type": "string"}}
_WRITE_FILE_ITEM_KEYS = tuple(_WRITE_FILE_ITEM_PROPERTIES)


def _write_file(
    ctx: ToolContext,
    path: str = "",
    content: str | None = None,
    files: List[Dict[str, str]] | None = None,
    root: str | None = None,
    mode: str = "overwrite",
    force: bool = False,
    bucket: str = "",
    skill_name: str = "",
    _resolved_binding: ResolvedResourceBinding | tuple[ResolvedResourceBinding, ...] | None = None,
) -> str:
    from ouroboros.tools.tool_resolution import inferred_file_root

    if not files and content is None:
        return publish_no_effect(ctx, ToolResult(
            status="error", code="TOOL_ARG_ERROR",
            text='⚠️ TOOL_ARG_ERROR (write_file): missing `content` for single-file write '
                 '(pass content="" explicitly for an empty file, or files=[{path, content}, ...] for batch writes).',
        ), tool_name="write_file")
    content = "" if content is None else content
    paths = [str(item.get("path") or "") for item in files if isinstance(item, dict)] if files else [path]
    root, root_error = inferred_file_root(ctx, "write_file", root, paths)
    if root_error:
        return root_error
    normalized, block = _access_or_block(ctx, root, "write")
    if block:
        return publish_no_effect(ctx, block, tool_name="write_file")
    notes = []
    if files is not None:
        refusal, notes = payload_item_feedback(
            ctx, files, _WRITE_FILE_ITEM_PROPERTIES, item_label="file",
            options={"root": normalized, "mode": mode, "force": force,
                     "bucket": bucket, "skill_name": skill_name},
        )
        if refusal:
            return refusal
    try:
        if _resolved_binding is None and files:
            bindings: ResolvedResourceBinding | tuple[ResolvedResourceBinding, ...] = tuple(
                _direct_resource_binding(
                    ctx, None, root=normalized, operation="write",
                    path=str(item.get("path") or ""), bucket=bucket, skill_name=skill_name,
                )
                for item in files
            )
        else:
            bindings = _direct_resource_binding(
                ctx, _resolved_binding, root=normalized, operation="write", path=path,
                bucket=bucket, skill_name=skill_name,
            ) if _resolved_binding is None else _resolved_binding
    except Exception as exc:
        prefix = "SKILL_PAYLOAD_ARG_ERROR" if normalized == "skill_payload" else "WRITE_FILE_ERROR"
        return f"⚠️ {prefix}: {exc}"
    binding_items = bindings if isinstance(bindings, tuple) else (bindings,)
    protected_block = next((
        f"⚠️ WRITE_FILE_BLOCKED: protected artifact path blocked: {reason}"
        for item in binding_items
        if (reason := block_reason_for_path(ctx, item.target_path, "write", item))
    ), "")
    if protected_block:
        return protected_block
    if normalized in {"active_workspace", "system_repo"}:
        from ouroboros.tools.git import _repo_write

        result = _repo_write(
            ctx, path=path, content=content, files=files or [], mode=mode, force=force,
            display_root=normalized, _resolved_binding=bindings,
        )
        return with_argument_notes(ctx, result, notes)
    if normalized in {"runtime_data", "skill_payload"}:
        if files:
            results = []
            binding_iter = iter(binding_items)
            for item in files:
                rel = str(item.get("path") or "")
                body = str(item.get("content") or "")
                item_binding = next(binding_iter, None)
                if item_binding is None:
                    results.append("⚠️ TOOL_ARG_ERROR: files must contain {path, content} objects.")
                    continue
                results.append(_data_write(
                    ctx,
                    rel,
                    body,
                    mode=mode,
                    bucket=bucket,
                    skill_name=skill_name,
                    display_root=normalized,
                    force=force,
                    _resolved_binding=item_binding,
                ))
            return with_argument_notes(ctx, _join_write_results(results), notes)
        return _data_write(
            ctx, path=path, content=content, mode=mode, bucket=bucket,
            skill_name=skill_name, display_root=normalized, force=force,
            _resolved_binding=binding_items[0],
        )
    from ouroboros.tools.git_repo_edit import NonRepoWriteReceipt

    tracker = NonRepoWriteReceipt(ctx, normalized, binding_items, write_atomic=write_text_atomic)
    try:
        if files:
            results = []
            failed = False
            binding_iter = iter(binding_items)
            for item in files:
                rel_path = str(item.get("path") or "")
                item_binding = next(binding_iter, None)
                if item_binding is None:
                    failed = True
                    results.append("⚠️ TOOL_ARG_ERROR: files must contain {path, content} objects.")
                    continue
                target = item_binding.target_path
                if normalized == "artifact_store":
                    block_reason = artifact_store_path_block_reason(
                        target, base_path=item_binding.base_path,
                    )
                    if block_reason:
                        failed = True
                        results.append(f"⚠️ WRITE_FILE_BLOCKED: artifact_store path blocked: {block_reason}")
                        continue
                body = str(item.get("content") or "")
                if mode == "append":
                    # Batch items honor the declared mode like the single-file path below:
                    # silently overwriting here destroyed every prior chunk of a chunked
                    # large-file write while reporting success (#447 D2).
                    if not tracker.land(target, body, append=True):  # append is intentionally NOT atomized
                        continue
                else:
                    # Deferral 5: batch items overwrite too — shrink-guard each (parity with the
                    # single-file path), force=true bypasses.
                    if (shrink := _check_data_shrink_guard(target, body, force)):
                        failed = True
                        results.append(shrink)
                        continue
                    if not tracker.land(target, body):  # crash-safe overwrite (G)
                        continue
                result = f"OK: wrote {_root_display_path(normalized, rel_path)} ({len(body)} chars)"
                if normalized == "user_files":
                    result, ok = tracker.capture_user_file(
                        target, rel_path, result, copy_artifact=copy_file_to_task_artifacts,
                    )
                    failed = failed or not ok
                results.append(result)
            body_text = _join_write_results(results, failed=failed) if results or not tracker.unchanged else ""
            return with_argument_notes(ctx, tracker.publish(body_text, failed=failed), notes)
        target = binding_items[0].target_path
        if normalized == "artifact_store":
            block_reason = artifact_store_path_block_reason(
                target, base_path=binding_items[0].base_path,
            )
            if block_reason:
                return f"⚠️ WRITE_FILE_BLOCKED: artifact_store path blocked: {block_reason}"
        if mode == "append":
            if not tracker.land(target, content, append=True):  # append is intentionally NOT atomized
                return tracker.publish("")
        else:
            # Deferral 5: shrink-guard the full overwrite (e.g. active_workspace rewrites)
            # — force=true bypasses, matching the tool-schema `force` description.
            if (shrink := _check_data_shrink_guard(target, content, force)):
                return shrink
            if not tracker.land(target, content):  # crash-safe full overwrite (G)
                return tracker.publish("")
        result = f"OK: wrote {_root_display_path(normalized, path)} ({len(content)} chars)"
        failed = False
        if normalized == "user_files":
            result, ok = tracker.capture_user_file(target, path, result, copy_artifact=copy_file_to_task_artifacts)
            failed = not ok
        return tracker.publish(result, failed=failed)
    except Exception as exc:
        return tracker.publish(f"⚠️ WRITE_FILE_ERROR: {type(exc).__name__}: {exc}", failed=True)


def _edit_text(
    ctx: ToolContext,
    path: str,
    old_str: str | None = None,
    new_str: str | None = None,
    root: str | None = None,
    bucket: str = "",
    skill_name: str = "",
    force: bool = False,
    edits: List[Dict[str, str]] | None = None,
    _resolved_binding: ResolvedResourceBinding | None = None,
    count: object = ABSENT,
) -> str:
    from ouroboros.tools.tool_resolution import inferred_file_root

    if count is not ABSENT:  # outside the schema (DEVELOPMENT 02): only count=1, or a null, has one meaning here
        if count is None or type(count) is int and count == 1 and edits is None:
            return with_argument_notes(ctx, _edit_text(
                ctx, path, old_str, new_str, root, bucket, skill_name, force, edits, _resolved_binding,
            ), [ignored_argument_note("count", count, "empty optional value" if count is None
                                      else "one replacement is edit_text's default")])
        kept = "".join(f", {key}={json.dumps(value)}" for key, value in (
            ("root", root), ("bucket", bucket), ("skill_name", skill_name), ("force", force)) if value)
        repair = ("count belongs inside each edit: edits=[{old_str, new_str, count}]" if edits is not None else
                  f"edit_text replaces exactly one occurrence; for counted replacements call edit_text(path="
                  f"{json.dumps(path)}{kept}, edits=[{{\"old_str\": <this call's old_str>, \"new_str\": <this call's "
                  f"new_str>, \"count\": {count if type(count) is int and count > 1 else '<occurrences>'}}}])")
        return publish_no_effect(ctx, argument_refusal(ctx, "TOOL_ARG_ERROR", [f"count={count!r}: {repair}"],
                                                       effect="Nothing was written."), tool_name="edit_text")
    root, root_error = inferred_file_root(ctx, "edit_text", root, [path])
    if root_error:
        return publish_no_effect(ctx, root_error, tool_name="edit_text")
    if edits is not None:
        if old_str is not None or new_str is not None:
            return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: use either edits or old_str/new_str, not both.", tool_name="edit_text")
        if not isinstance(edits, list) or not edits:
            return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: edits must be a non-empty array.", tool_name="edit_text")
        from ouroboros.tools.edit_ops import _edit_batch

        if any(not isinstance(item, dict) or "path" in item for item in edits):
            return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: each edit must contain old_str/new_str/count only; path belongs to the call.", tool_name="edit_text")
        return _edit_batch(
            ctx, [{"path": path, **item} for item in edits], root=root,
            bucket=bucket, skill_name=skill_name, force=force,
            _resolved_binding=tuple(_resolved_binding for _ in edits) if _resolved_binding else None,
            source_tool="edit_text",
        )
    if not isinstance(old_str, str) or not old_str or not isinstance(new_str, str):
        return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: old_str must be non-empty and new_str must be a string.", tool_name="edit_text")

    normalized, block = _access_or_block(ctx, root, "edit")
    if block:
        return publish_no_effect(ctx, block, tool_name="edit_text")
    try:
        binding = _direct_resource_binding(
            ctx, _resolved_binding, root=normalized, operation="edit", path=path,
            bucket=bucket, skill_name=skill_name,
        )
    except Exception as exc:
        prefix = "SKILL_PAYLOAD_ARG_ERROR" if normalized == "skill_payload" else "EDIT_TEXT_ERROR"
        return publish_no_effect(ctx, f"⚠️ {prefix}: {exc}", tool_name="edit_text")
    from ouroboros.tools.edit_ops import _edit_mutation_block

    if mutation_block := _edit_mutation_block(ctx, binding, path):
        if mutation_block.startswith("skill provenance") and (normalized == "skill_payload" or binding.skill_name):
            return publish_no_effect(ctx, f"⚠️ STR_REPLACE_BLOCKED: {mutation_block}", tool_name="edit_text")
        return publish_no_effect(ctx, f"⚠️ EDIT_TEXT_BLOCKED: {mutation_block}", tool_name="edit_text")
    bound_skill_payload = bool(
        binding.skill_name
        and binding.source in {"external", "clawhub", "ouroboroshub", "native", "user_repo"}
    )
    if normalized in {"active_workspace", "system_repo"} and not bound_skill_payload:
        from ouroboros.tools.git import _str_replace_editor

        result = _str_replace_editor(
            ctx, path=path, old_str=old_str, new_str=new_str,
            display_root=normalized, force=force, _resolved_binding=binding,
        )
        short_form = decide_payload_short_form(
            bucket=bucket,
            skill_name=skill_name,
            path_text=path,
            repo_dir=pathlib.Path(ctx.repo_dir),
            drive_root=pathlib.Path(ctx.drive_root),
        )
        if short_form.ignored_reason:
            from ouroboros.tools.tool_result import append_published_text

            # The editor's typed receipt (its changed paths) stays paired with the returned text.
            result = append_published_text(ctx, result, f"\n⚠️ SKILL_SHORT_FORM_IGNORED: {short_form.ignored_reason}.")
        return result
    selected_payload = normalized == "skill_payload" or bound_skill_payload
    try:
        target = binding.target_path
        from ouroboros import work_domain  # a work file is read and written as the work domain

        try:
            text = work_domain.read_text(target)
        except FileNotFoundError:
            return publish_no_effect(ctx, f"⚠️ EDIT_TEXT_ERROR: file not found: {_root_display_path(normalized, path)}", tool_name="edit_text")
        except OSError as exc:
            return publish_no_effect(ctx, f"⚠️ EDIT_TEXT_ERROR: {type(exc).__name__}: {exc}", tool_name="edit_text")
        new_text, match_error = _str_match_replace(
            text, old_str, new_str, _root_display_path(normalized, path), "EDIT_TEXT_ERROR"
        )
        if match_error:
            return publish_no_effect(ctx, match_error, tool_name="edit_text")
        if normalized == "artifact_store" and new_text == text:  # an exact no-op edit on the shelf writes nothing
            from ouroboros.tools.git_repo_edit import _holds_exactly, _unchanged_result

            if _holds_exactly(target, new_text):
                return _unchanged_result(ctx, [_root_display_path(normalized, path)], binding.base_path)
        from ouroboros.tools.edit_ops import _edit_content_block, newline_normalization_note

        newline_note = newline_normalization_note(target)
        if content_block := _edit_content_block(binding, new_text, force):
            return publish_no_effect(ctx, content_block, tool_name="edit_text")
        constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
        repair = selected_payload and constraint and constraint.has_selected_skill
        if repair:
            from ouroboros.skill_repair_admission import repair_write_cas_error

            refusal = repair_write_cas_error(
                binding.state_drive_root, constraint, task_id=ctx.task_id, repair_task=True,
            )
            if refusal:
                return refusal
        from ouroboros.tools.edit_ops import edit_source_line, numbered_edit_preview

        replacement_offset = text.index(old_str)
        replacement_line = edit_source_line(text, replacement_offset)
        local_edit = None
        if work_domain.is_work(target):
            work_domain.write_text(target, new_text)
        else:
            if repair:
                from ouroboros.skill_repair_admission import confirm_local_text_edit

                local_edit = confirm_local_text_edit(ctx, binding, [(target, text, new_text)])
            write_text_atomic(target, new_text)
        if repair:
            from ouroboros.skill_repair_admission import advance_repair_expected_hash

            advance_repair_expected_hash(binding.state_drive_root, constraint, task_id=ctx.task_id, local_edit=local_edit)
        if selected_payload:
            context_preview = numbered_edit_preview(new_text, [replacement_offset])
            result = (
                f"✅ Replaced in {_root_display_path(normalized, path)} "
                f"(line {replacement_line}; resolved_root={binding.base_path}; "
                f"source={binding.source}).\nContext:\n{context_preview}\n\n"
                "File is on disk but NOT committed.\n"
                "Run skill_review for this skill before enabling or declaring it ready."
            )
            from ouroboros.tools.git_repo_edit import _with_path_facts

            # A bound payload in active_workspace/system_repo is written here, not by the Git editor: the same
            # typed receipt of the target this binding resolved names it for the result review.
            return _with_path_facts(
                ctx, "edit_text", result + (f"\n{newline_note}" if newline_note else ""),
                binding.base_path, [target.relative_to(binding.base_path).as_posix()],
                logical_root=binding.root if binding.root != "active_workspace" else "",
            )
        result = (
            f"OK: edited {_root_display_path(normalized, path)} "
            f"(line {replacement_line}; resolved_root={binding.base_path}; source={binding.source})"
        )
        from ouroboros.tools.edit_ops import _partial_write_failure, numbered_edit_preview

        result += f"\nContext:\n{numbered_edit_preview(new_text, [replacement_offset])}"
        captured_version = ""
        if normalized == "user_files":
            try:
                record = copy_file_to_task_artifacts(ctx, target, kind="user_file")
                if not record:
                    raise OSError("user file recovery copy was not registered")
                if isinstance(record, dict) and record.get("sha256"):
                    captured_version = f"sha256:{record['sha256']}"
            except Exception as exc:  # the edit itself landed; say so instead of a refusal
                rel = target.relative_to(binding.base_path).as_posix() if target.is_relative_to(binding.base_path) else str(target)
                return _partial_write_failure(
                    ctx, [rel], "edit_text", "EDIT_TEXT_ERROR",
                    f"{rel} WAS written but its user artifact registration failed: {exc}", binding)
            result += f"\nARTIFACT_OUTPUTS: registered user file -> artifact_store:{record.get('name')}"
        if newline_note:
            result += f"\n{newline_note}"
        if normalized in {"artifact_store", "task_drive", "user_files"} and (
                normalized == "user_files" or target.is_relative_to(binding.base_path)):  # (#4314)
            from ouroboros.tools.git_repo_edit import _with_path_facts, version_witness

            rel = target.relative_to(binding.base_path).as_posix() if target.is_relative_to(binding.base_path) else str(target)
            versions = ({rel: version_witness(new_text)} if normalized == "artifact_store"
                        else ({rel: captured_version} if captured_version else None))
            return _with_path_facts(ctx, "edit_text", result, binding.base_path, [rel], logical_root=normalized,
                                    versions=versions)
        return result
    except FileNotFoundError:
        return f"⚠️ EDIT_TEXT_ERROR: file not found: {_root_display_path(normalized, path)}"
    except Exception as exc:
        return f"⚠️ EDIT_TEXT_ERROR: {type(exc).__name__}: {exc}"


setattr(_edit_text, "_hidden_legacy_params", ("count",))
_MAX_SEARCH_RESULTS = 200
# Search file-skip helper and caps live in ouroboros.code_search_rg (the search
# module SSOT); imported with the historical private names used by call sites.
from ouroboros.code_search_rg import (  # noqa: E402
    MAX_SEARCH_FILES_SCANNED as _MAX_SEARCH_FILES_SCANNED,
    _search_wall_clock_sec,
    is_search_skippable as _is_search_skippable,  # noqa: F401 — re-exported for tests/call sites
    search_skip_reason as _search_skip_reason, matches_include,
    MATCH_WINDOW_CHARS, match_window, search_text,
)


@completed_local_read
def _code_search(ctx: ToolContext, query: str, path: str = ".",
                 regex: bool = False, max_results: int = 200,
                 include: str = "", root: str = "active_workspace",
                 bucket: str = "", skill_name: str = "",
                 _resolved_binding: ResolvedResourceBinding | None = None) -> str:
    """Search repo text with optional regex, path, glob, and result cap."""
    if not query:
        return "⚠️ SEARCH_ERROR: query is required."
    if not isinstance(query, str):
        return "⚠️ SEARCH_ERROR: query must be a string."
    # Validate a regex query UP FRONT, before any path fact: an invalid pattern is an
    # error whatever the path, and the contract holds for BOTH the ripgrep path and the
    # Python fallback. ripgrep accepts some malformed patterns permissively (e.g. an
    # unterminated '[' yields "no matches" instead of erroring), so without this the rg
    # path would silently swallow an invalid regex while only the fallback rejected it.
    # Non-regex queries are matched literally and need no check.
    if regex:
        try:
            re.compile(query)
        except re.error as e:
            return f"⚠️ SEARCH_ERROR: invalid regex: {e}"
    normalized, block = _access_or_block(ctx, root, "search")
    if block:
        return block
    try:
        binding = _direct_resource_binding(
            ctx, _resolved_binding, root=normalized, operation="search", path=path,
            bucket=bucket, skill_name=skill_name, allow_virtual=True,
        )
    except UserFilesPathBlockedError as exc:
        return f"⚠️ USER_FILES_PATH_BLOCKED: {exc}"
    except Exception as exc:
        return f"⚠️ SEARCH_ERROR: {type(exc).__name__}: {exc}"
    if normalized == "runtime_data" and (b := _project_store_access_block(binding.target_path.relative_to(binding.base_path).as_posix())):
        return b

    max_results = min(max(1, max_results), _MAX_SEARCH_RESULTS)
    root_path = binding.base_path
    display_path = binding.target_path.relative_to(root_path).as_posix() if normalized in {"active_workspace", "system_repo"} else path
    display_search_path = _root_display_path(normalized, display_path)
    search_root = binding.target_path
    if normalized != "user_files":
        # Reject a search ROOT that escapes its resource root (e.g. the requested path is an
        # in-tree symlink pointing outside — untrusted child project/deliverable trees) BEFORE
        # any rg/os.walk. Parity with _list_dir + the per-file _path_allowed_for_rg guard.
        try:
            search_root.relative_to(root_path.resolve(strict=False))
        except ValueError:
            return f"⚠️ SEARCH_ERROR: path escapes root: {display_search_path}"
    runtime_check = _runtime_data_read_check(ctx, root=binding.root)
    if runtime_block := runtime_check(search_root):
        return runtime_block
    protected_root_block = block_reason_for_path(
        ctx, search_root, "static_introspection", binding
    )
    if protected_root_block:
        return protected_root_block
    # An admitted, absent path is an ordinary discovery miss: a typed warning
    # (parity with list_files/read_file), never a denial or an invalid query.
    from ouroboros import work_domain
    from ouroboros.task_source_views import append_fallback_virtual_matches, has_virtual_source, logical_virtual_path, merge_virtual_search

    # A work root is searched by held descriptors only (``work_domain``): no service process opens its paths, so the
    # ripgrep path is the service's own roots' and a link is named, never followed.
    work = work_domain.is_work(search_root)
    search_kind = work_domain.kind(search_root) if work else ""
    vroot = search_root if work else logical_virtual_path(ctx, binding, search_root)  # where saved sources are looked up
    virtual = (not work) and has_virtual_source(vroot)
    if not (search_kind not in ("", "missing") if work else (search_root.exists() or virtual)):
        return f"⚠️ SEARCH_NOT_FOUND: path not found: {display_search_path}"
    protected_root_read_block = block_reason_for_path(
        ctx, search_root, "read_bytes", binding
    )
    if protected_root_read_block and (search_kind == "file" if work else search_root.is_file()):
        return protected_root_read_block
    root_resolved = work_domain.settle(root_path)  # a work root keeps its spelling; any other resolves as before
    _rt_search_root = str(root_resolved) if normalized == "runtime_data" else ""
    # Filter receipt (D3, capinv-447): every file present under the search root
    # but excluded before reading is COUNTED by typed reason, so "No matches"
    # can honestly distinguish a clean empty result from a filtered one.
    search_drops: dict[str, int] = {}

    def _drop(reason: str) -> bool:
        search_drops[reason] = search_drops.get(reason, 0) + 1
        return False

    def _path_allowed_for_rg(fp: pathlib.Path, *, virtual: bool = False, size: int | None = None) -> bool:
        # Resolve, then CONFINE to the resource root: a path whose resolved target
        # escapes it (e.g. an in-root symlink to outside) is rejected — no leak.
        try:
            fp = pathlib.Path(fp).resolve(strict=False)
            rel_parts = fp.relative_to(root_resolved).parts
        except Exception:
            return _drop("escapes_root")
        # runtime_data per-project store is reachable only via project-scoped tools.
        if normalized == "runtime_data" and rel_parts and str(rel_parts[0]).casefold() == "projects":
            return _drop("project_store_scoped")
        if normalized == "user_files" and user_files_path_block_reason(ctx, fp, operation="search"):
            return _drop("user_files_policy")
        if runtime_check(fp):
            return _drop("runtime_data_policy")
        if block_reason_for_path(ctx, fp, "read_bytes", binding):
            return _drop("protected_artifact")
        skip = _search_skip_reason(fp, virtual=virtual, size=size)
        if skip:
            return _drop(skip)
        return True

    import time as _time
    _search_t0 = _time.monotonic()  # start the wall-clock budget BEFORE rg, so a
    # subsequent fallback degradation shares ONE budget (not a fresh 2nd one).
    try:
        from ouroboros.code_search_rg import RgSearchResult, format_search_result, search_with_rg

        if not work and (search_root.is_dir() or (virtual and not search_root.is_file())):
            rg_res = (search_with_rg(search_root, query, regex=bool(regex), include=include, max_results=max_results, path_allowed=_path_allowed_for_rg)
                      if search_root.is_dir() else RgSearchResult([], False, False, False, 0))
            rg_res = merge_virtual_search(rg_res, search_root, query, regex=bool(regex), include=include, max_results=max_results,
                                          path_allowed=_path_allowed_for_rg, deadline=_search_t0 + _search_wall_clock_sec(), dropped=search_drops,
                                          logical_root=vroot)
            return format_search_result(display_path=display_search_path, root_name=normalized, root_path=root_path,
                                        query=query, regex=bool(regex), max_results=max_results, result=rg_res, dropped=search_drops)
    except (FileNotFoundError, RuntimeError, subprocess.SubprocessError, OSError) as e:
        logging.getLogger(__name__).debug("search_code: ripgrep unavailable, using fallback: %s", e)

    try:
        # Degrade to the policy-aware Python scanner for rg absent/failed/timeout
        # AND OSError (wrong-arch/non-executable bundled rg -> 'Exec format
        # error'). MemoryError etc. still propagate rather than silently degrade.
        pattern = re.compile(query if regex else re.escape(query))
    except re.error as e:
        return f"⚠️ SEARCH_ERROR: invalid regex: {e}"

    matches: List[str] = []
    files_searched = 0
    search_drops.clear()  # the fallback re-walks the tree; drop any partial rg counts
    truncated = False
    files_capped = False
    deadline_hit = False
    # search_code on a single FILE: os.walk yields nothing for a file path, which
    # would make the search a silent no-op. Feed the scanner a one-file "walk".
    if (search_kind == "file") if work else search_root.is_file():
        _walker = [(str(search_root.parent), [], [search_root.name])]
    else:
        _walker = work_domain.walk(search_root) if work else os.walk(str(search_root))
    # Bound TOTAL (rg attempt + this fallback walk) to one budget, but always grant
    # the fallback a small floor so an rg that ate the budget still makes some progress.
    _search_deadline = max(_search_t0 + _search_wall_clock_sec(), _time.monotonic() + 5.0)
    for dirpath, dirnames, filenames in _walker:
        # Wall-clock cap: the file-count cap bounds memory but a walk over a very
        # large root (user_files == / under a bench HOME) can traverse for minutes.
        if _time.monotonic() > _search_deadline:
            deadline_hit = True  # ran out of TIME (distinct from the file-count cap)
            break
        # Prune skipped dirs in-place. For runtime_data, also prune the top-level
        # per-project store (reachable only via the project-scoped tools).
        from ouroboros.code_intelligence import SKIP_DIRS

        # SKIP_DIRS pruning is a documented walk convention (parity with rg's
        # skip of .git/node_modules); POLICY prunes below are counted — a whole
        # subtree removed by policy must not read as "0 files searched" with no
        # receipt (#447 D3).
        dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
        if normalized == "runtime_data" and str(pathlib.Path(dirpath).resolve(strict=False)) == _rt_search_root:
            for d in dirnames:
                if d.casefold() == "projects":
                    _drop("project_store_scoped")
            dirnames[:] = [d for d in dirnames if d.casefold() != "projects"]
        if normalized == "user_files":
            kept_dirs = []
            for d in dirnames:
                if user_files_path_block_reason(ctx, pathlib.Path(dirpath) / d, operation="search"):
                    _drop("user_files_policy")
                else:
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            fp = pathlib.Path(dirpath) / fname

            if not matches_include(fname, include):
                continue

            if normalized == "user_files" and user_files_path_block_reason(ctx, fp, operation="search"):
                _drop("user_files_policy")
                continue
            if runtime_check(fp):
                _drop("runtime_data_policy")
                continue
            if block_reason_for_path(ctx, fp, "read_bytes", binding):
                _drop("protected_artifact")
                continue

            if _skip := _search_skip_reason(fp):
                _drop(_skip)
                continue

            # CONFINE to the root before reading (parity with the rg path's _path_allowed_for_rg
            # and _list_dir): a resolved file escaping the root — e.g. an in-tree symlink in an
            # untrusted child project/deliverable tree — must never have its target read out.
            try:
                work_domain.settle(fp).relative_to(root_resolved)
            except (OSError, ValueError):
                _drop("escapes_root")
                continue

            if files_searched >= _MAX_SEARCH_FILES_SCANNED:
                files_capped = True
                break

            try:
                text, decodable = search_text(work_domain.read_bytes(fp) if work else fp.read_bytes())
            except Exception:
                _drop("read_error")
                continue

            files_searched += 1
            rel = fp.relative_to(root_path).as_posix()

            # These lines are read_file's own (universal newlines, splitlines, code points).
            for lineno, line in enumerate(text.splitlines(), 1):
                if found := pattern.search(line):
                    shown = line.rstrip() if len(line) <= MATCH_WINDOW_CHARS else match_window(
                        line, found.start(), found.end(), count=sum(1 for _ in pattern.finditer(line)),
                        read_line=lineno if decodable else 0)
                    matches.append(f"{_root_display_path(normalized, rel)}:{lineno}: {shown}")
                    if len(matches) >= max_results:
                        truncated = True
                        break
            if truncated:
                break
        if truncated or files_capped or deadline_hit:
            break
    if not work and not truncated and not files_capped and not deadline_hit:  # so the saved sources' three facts are the answer's
        vf, truncated, files_capped, deadline_hit = append_fallback_virtual_matches(
            matches, search_root, root_path, lambda r: _root_display_path(normalized, r), query,
            regex=bool(regex), include=include, max_results=max_results,
            path_allowed=_path_allowed_for_rg, deadline=_search_deadline, dropped=search_drops, logical_root=vroot,
        )
        files_searched += vf

    # A deadline cutoff means even a "no matches" may be INCOMPLETE (parity with the rg
    # path's deadline signal) — never let a timed-out fallback read as authoritative empty.
    deadline_note = (
        " Search stopped at the time budget before the whole tree was scanned — results "
        "may be incomplete; narrow the path or glob, or raise OUROBOROS_SEARCH_CODE_WALL_SEC."
        if deadline_hit else ""
    )
    protected_omitted = search_drops.get("protected_artifact", 0)
    # Filter receipt for the remaining ordinary exclusions (D3): oversized,
    # symlinks, excluded names, unreadable, policy-scoped — never silent.
    from ouroboros.code_search_rg import format_dropped_files_note

    other_dropped_note = format_dropped_files_note({
        key: count for key, count in search_drops.items()
        if key != "protected_artifact"
    })
    if not matches:
        suffix = f" {protected_omitted} protected artifact file(s) omitted." if protected_omitted else ""
        cap_note = f" Scan stopped after {_MAX_SEARCH_FILES_SCANNED} files — narrow the path or glob." if files_capped else ""
        return f"No matches found for {'regex' if regex else 'literal'} `{query}` in {display_search_path} ({files_searched} files searched).{suffix}{other_dropped_note}{cap_note}{deadline_note}"

    header = f"Found {len(matches)} match{'es' if len(matches) != 1 else ''} in {display_search_path} ({files_searched} files searched)"
    if files_capped:
        header += f" — scan stopped at {_MAX_SEARCH_FILES_SCANNED} files (narrow the path or glob)"
    if truncated:
        header += f" — truncated at {max_results} results"
    if deadline_hit:
        header += " — stopped at the time budget (results may be incomplete)"
    if protected_omitted:
        header += f" — {protected_omitted} protected artifact file(s) omitted"
    if other_dropped_note:
        header += " —" + other_dropped_note.rstrip(".")
    return header + "\n\n" + "\n".join(matches)


def _forward_to_worker(
    ctx: ToolContext, task_id: str, message: str, relayed_from_task_id: str = "", reply_to: dict | None = None,
) -> str:
    """Write task context to the recipient's mailbox, never owner text.
    Descendants receive ancestor/relayed context; contributions inside one tree
    (parent, sibling, any task sharing the root) retain their relation. Listed
    roots and inline Presence receive independent task context. Receipts prove
    persistence, not a read, in the recipient's drive, and say when its own sleep will not wake on it (``letter_waits``)."""
    from ouroboros.owner_mailbox import (
        PEER_RELATION_LABELS, PROVENANCE_INDEPENDENT_TASK, PROVENANCE_PEER_TASK, TASK_MESSAGE_MAX_CHARS,
        write_task_message,
    )
    from ouroboros.peer_roster import (
        durable_descendant_of, independent_message_target, peer_contribution_admission,
    )
    from ouroboros.task_results import STATUS_REQUESTED, STATUS_RUNNING, STATUS_SCHEDULED, validate_task_id
    from ouroboros.task_status import FINAL_STATUSES, load_effective_task_result

    try:
        tid = validate_task_id(task_id)
        reply_to = validate_reply_target(ctx, reply_to, recipient=tid)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (forward_to_worker): {exc}"
    if len(str(message or "")) > TASK_MESSAGE_MAX_CHARS:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            f"⚠️ TOOL_ARG_ERROR (forward_to_worker): message is {len(str(message))} chars; the "
            f"limit is {TASK_MESSAGE_MAX_CHARS} chars. Nothing was written — shorten the "
            "message (it is never truncated or spilled to an artifact).")))
    metadata = getattr(ctx, "task_metadata", {}) if isinstance(getattr(ctx, "task_metadata", {}), dict) else {}
    status_drive_root = pathlib.Path(str(metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
    data = load_effective_task_result(status_drive_root, tid)
    status = str(data.get("status") or "").lower()
    if not data:
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(f"⚠️ TASK_NOT_FOUND: task {tid} is not registered.")))
    if status in FINAL_STATUSES:
        # The record is on the caller's status root, so get_task_result reads it where the caller may call it
        # (a not-started promotion answers with its own notice instead, so no read is named for it).
        from ouroboros.promotion_intent import promotion_intent_notice
        from ouroboros.tools.arg_feedback import repair_call_available

        read = (f" get_task_result(task_id={tid!r}) reads its result."
                if repair_call_available(ctx, "get_task_result") and not promotion_intent_notice(tid, data) else "")
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(
            f"⚠️ TASK_NOT_ACTIVE: task {tid} is already {status}; the message was not delivered.{read}")))
    # A requested child's mailbox exists in its recorded drive from the request on: its words are
    # read when it starts, or stay in its result as unread mail, the same receipt a queued one gives.
    if status not in (STATUS_RUNNING, STATUS_SCHEDULED, STATUS_REQUESTED):
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(f"⚠️ TASK_NOT_ACTIVE: task {tid} is {status or 'unknown'}, neither running nor queued.")))
    # Cancellation may still report running; consult intent and legacy latch
    # before accepting new steering, just as steer_task/mailbox do.
    try:
        from ouroboros.cancel_intents import cancel_pending

        if cancel_pending(status_drive_root, tid):
            return (
                _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(f"⚠️ TASK_CANCEL_PENDING: task {tid} has a pending cancellation — the "
                "supervisor is tearing it down; the message was NOT delivered. Wait for "
                "the settled outcome or start a new task.")))
            )
    except Exception:
        log.debug("forward_to_worker cancel-pending check failed for %s", tid, exc_info=True)
    current_task_id = str(getattr(ctx, "task_id", "") or "").strip()
    if not current_task_id:
        return "⚠️ TASK_FORBIDDEN: forward_to_worker requires an active task context."
    relayed_from = str(relayed_from_task_id or "").strip()
    provenance = "ancestor_task"
    relation = ""
    listed_root = None
    if not durable_descendant_of(status_drive_root, tid, data, current_task_id):
        # Same-tree peer admission precedes the independent roster; it refuses
        # relay and reads cancellation strictly.
        relation, refusal = peer_contribution_admission(
            status_drive_root, current_task_id, metadata, tid, data, relayed_from=relayed_from)
        if refusal is not None:
            return _publish_tool_result(ctx, refusal)
        if relation:
            provenance = PROVENANCE_PEER_TASK
        else:
            listed_root = independent_message_target(status_drive_root, tid, data)
            if listed_root is None:
                return (f"⚠️ TASK_FORBIDDEN: task {tid} is neither a descendant of the current task, nor a task "
                        "in its tree (the parent nor a sibling nor any task sharing its root), nor an active "
                        "independent root the host lists or an inline Presence mailbox.")
            if relayed_from:
                return f"⚠️ TASK_FORBIDDEN: a relayed message reaches only your own descendants; task {tid} is an independent recipient."
            provenance = PROVENANCE_INDEPENDENT_TASK
    if relayed_from:
        try:
            relayed_from = validate_task_id(relayed_from)
        except ValueError as exc:
            return f"⚠️ TOOL_ARG_ERROR (forward_to_worker): {exc}"
        source = load_effective_task_result(status_drive_root, relayed_from)
        if not source or not durable_descendant_of(
            status_drive_root, relayed_from, source, current_task_id,
        ):
            return (
                f"⚠️ TASK_FORBIDDEN: relay source {relayed_from} is not a child or "
                "descendant of the current task."
            )
        provenance = "peer_via_ancestor"
    child_drive = str(data.get("child_drive_root") or data.get("headless_child_drive_root") or data.get("drive_root") or "").strip()
    if not child_drive and listed_root is not None:
        child_drive = str(listed_root.get("drive_root") or "").strip()
    # The recipient drains ITS recorded drive, else the canonical status root — never
    # the sender's ``ctx.drive_root`` (a forked sender's private execution drive).
    mailbox_drive = pathlib.Path(child_drive) if child_drive else status_drive_root
    from ouroboros.install_identity import StoreForeign

    try:
        written = write_task_message(
            mailbox_drive,
            message,
            task_id=tid,
            source_task_id=current_task_id,
            provenance=provenance,
            relayed_from_task_id=relayed_from,
            msg_id=uuid.uuid4().hex,
            relation=relation,
            **({"reply_to": reply_to} if reply_to else {}),
        )
    except StoreForeign as exc:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
            f"⚠️ TASK_FOREIGN_INSTALL: task {tid}'s mailbox {exc}; the message was NOT delivered."),
            meta={"reason": exc.reason, "path": str(exc.path)}))
    if not written:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR", text=(f"⚠️ TASK_MESSAGE_UNWRITTEN: message to task {tid} was not persisted.")))
    from ouroboros.owner_mailbox import MAIL_QUEUED, MAIL_RETAINED_UNREAD, mail_write_receipt, mailbox_drain_ended

    try:
        drain_ended = mailbox_drain_ended(mailbox_drive, tid)
    except Exception:
        drain_ended = False
    receipt = mail_write_receipt(status, drain_ended=drain_ended)["receipt"]
    from ouroboros.model_sleep import letter_waits  # the recipient record this call read: no further read
    waits = "" if receipt == MAIL_RETAINED_UNREAD else letter_waits(data, current_task_id)
    if receipt == MAIL_RETAINED_UNREAD:
        return (f"Message forwarded to task {tid}: written to its mailbox ({MAIL_RETAINED_UNREAD}); task {tid}'s "
                "own drain has already ended, so no checkpoint will read it: its result keeps it as unread mail. "
                "Files cannot be attached to messages between tasks.")
    if listed_root is not None and listed_root.get("target_kind") == "inline_presence":
        observation = json.dumps(listed_root["execution_observation"], ensure_ascii=False, sort_keys=True)
        return (f"Message forwarded to task {tid}: written to its mailbox as a message from this task "
                "(independent_task, never owner text). This proves persistence, not that its model read it; "
                "if the turn continues, its checkpoint can read it. "
                f"execution_observation={observation}. Files cannot be attached to messages between tasks.")
    # A Presence root reached from inside its own tree keeps the shared execution
    # observation on the receipt (persistence proof, not a read), as the roster path gives it.
    presence = data.get("execution_observation") if provenance == PROVENANCE_PEER_TASK else None
    observed = (f" execution_observation={json.dumps(presence, ensure_ascii=False, sort_keys=True)}."
                if isinstance(presence, dict) and presence.get("kind") == "presence" else "")
    as_peer = PEER_RELATION_LABELS.get(relation, {}).get("receipt") or relation
    if receipt == MAIL_QUEUED:
        as_from = (f" as a message from a peer task ({as_peer}; never owner text or an ancestor's steering)"
                   if provenance == PROVENANCE_PEER_TASK else " as a message from this task (never owner text)"
                   if listed_root is not None else "")
        return (f"Message forwarded to task {tid}: written to its mailbox{as_from} ({MAIL_QUEUED}). "
                "Read status is unconfirmed. If the task ends before reading the message, its result keeps it "
                f"as unread mail.{observed}{waits} Files cannot be attached to messages between tasks.")
    if provenance == PROVENANCE_PEER_TASK:
        # A Presence turn may already be over: persistence is proven, a read is not.
        read_note = ("This proves persistence, not that its model read it; if the turn continues, "
                     "its checkpoint can read it." if observed else "it reads it at its next checkpoint.")
        return (f"Message forwarded to task {tid}: written to its mailbox as a message from a peer task "
                f"({as_peer}; never owner text or an ancestor's steering){'.' if observed else ';'} "
                f"{read_note}{observed}{waits} Files cannot be attached to messages between tasks.")
    if listed_root is not None:
        return (f"Message forwarded to task {tid}: written to its mailbox as a message from this task "
                f"(never owner text); it reads it at its next checkpoint.{waits} Files cannot be attached to messages between tasks.")
    return f"Message forwarded to task {tid}" + (f".{waits}" if waits else "")


def get_tools() -> List[ToolEntry]:
    from ouroboros.tools.edit_ops import _EDIT_BATCH_ITEM_PROPERTIES, _EDIT_BATCH_ITEM_REQUIRED, _FILE_ROOT_DESCRIPTION
    return [
        ToolEntry("read_file", {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text file from a declared resource root. "
                "With root omitted, relative paths use active_workspace; absolute paths select their permitted physical root, including user_files for home paths. "
                "Use max_lines (default 2000) and start_line (default 1) to read large files in chunks. "
                "The result header shows root:path and 'lines X\u2013Y of Z'; each displayed source line has a cat -n style number and tab. "
                "Line numbers are display guides, not file content: exclude them when copying edit context. "
                "Prefer this over cat/head/sed-as-reader in run_command; to locate code first use query_code "
                "(symbols/definitions/callers) or search_code (text/regex), then read_file the hit."
            ),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files", "subagent_projects", "deliverables"], "description": _FILE_ROOT_DESCRIPTION},
                "max_lines": {"type": "integer", "default": 2000,
                              "description": "Maximum number of lines to return (default 2000)."},
                "start_line": {"type": "integer", "default": 1,
                               "description": "1-indexed line to start reading from (default 1 = beginning)."},
                "start_char": {"type": "integer", "default": 0,
                               "description": "Source-character cursor: skip this many characters (Unicode code points) "
                                              "of the selected source window before adding display line numbers. Use it "
                                              "to advance WITHIN a single line longer than what one turn can hold; a "
                                              "partial result view names the exact start_char of its omitted range."},
                "max_chars": {"type": "integer", "minimum": 1,
                              "description": "Exact source-character budget for THIS view of the selected window, counted "
                                             "after start_char; display line numbers are not counted. Choose the piece instead "
                                             "of having the result cut from outside; the header names the next start_char. "
                                             "Omit for the whole window."},
                "bucket": {"type": "string", "description": "Required only for root=skill_payload."},
                "skill_name": {"type": "string", "description": "Required only for root=skill_payload."},
            }, "required": ["path"]},
        }, _read_file),
        ToolEntry("list_files", {
            "name": "list_files",
            "description": "List a directory, or use depth/include for a bounded live tree. Gaps make complete=false. "
                           "Generated subtrees are skipped only in code roots; symlink directories are not followed.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "default": "."},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files", "subagent_projects", "deliverables"], "description": _FILE_ROOT_DESCRIPTION},
                "max_entries": {"type": "integer", "default": 500},
                "depth": {"type": "integer", "minimum": 1, "maximum": 20, "default": 1, "description": "Tree levels; depth=1 with no include preserves the ordinary one-directory listing."},
                "include": {"type": "string", "description": "Optional basename glob, including braces such as *.{py,js}; directories are traversed but not returned as matches."},
                "max_scan": {"type": "integer", "minimum": 1, "maximum": 20000, "default": 2000, "description": "Opt-in tree's examined-entry bound, not just match count; one additional lookahead detects a cut directory. Packed checkpoints are omitted with a direct listing recipe."},
                "bucket": {"type": "string", "description": "Required only for root=skill_payload."},
                "skill_name": {"type": "string", "description": "Required only for root=skill_payload."},
            }, "required": []},
        }, _list_files),
        ToolEntry("write_file", {
            "name": "write_file",
            "description": (
                (
                'Create, overwrite or append UTF-8 files using path+content or files=[...]. Canonical output uses '
                'root=artifact_store, created lazily. Omitted root selects active_workspace for relative paths and the '
                'permitted physical root for absolute paths. Repo overwrites return a diff; check it. Invalid '
                "Python/JSON is blocked unless force=true. Use mode='append' for chunks. bucket/skill_name apply only "
                'to skill_payload.'
            )
            ),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "files": {"type": "array", "items": {"type": "object",
                    "properties": {k: dict(v) for k, v in _WRITE_FILE_ITEM_PROPERTIES.items()},
                    "required": list(_WRITE_FILE_ITEM_KEYS)}},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files"], "description": _FILE_ROOT_DESCRIPTION},
                "mode": {"type": "string", "enum": ["overwrite", "append"], "default": "overwrite"},
                "force": {"type": "boolean", "default": False, "description": "Bypass the shrink guard for an intentional full rewrite on any root where it applies (active_workspace via the repo guard; runtime_data/task_drive/skill_payload/artifact_store/user_files via the data-plane guard)."},
                "bucket": {
                    "type": "string",
                    "description": "Skill payload bucket — set ONLY when root=skill_payload (skill authoring); leave empty for normal file edits.",
                },
                "skill_name": {
                    "type": "string",
                    "description": "Skill slug — set ONLY when root=skill_payload; leave empty otherwise.",
                },
            }, "required": []},
        }, _write_file, is_code_tool=True),
        ToolEntry("edit_text", {
            "name": "edit_text",
            "description": (
                "Replace exactly one occurrence of old_str with new_str in a file, "
                "or pass edits=[{old_str,new_str,count?}, ...] for ordered atomic "
                "replacements in that SAME file. Do not mix the forms. "
                "With root omitted, relative paths use active_workspace; absolute paths select their permitted physical root, including user_files for home paths. Result messages show root:path. "
                "For several files use edit_batch or apply_patch; editor calls run one after another in call order. "
                "Set bucket/skill_name ONLY for root=skill_payload (skill authoring); leave empty for normal edits."
            ),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "edits": {"type": "array", "minItems": 1, "items": {"type": "object",
                          "properties": {k: dict(v) for k, v in _EDIT_BATCH_ITEM_PROPERTIES.items() if k != "path"},
                          "required": [k for k in _EDIT_BATCH_ITEM_REQUIRED if k != "path"]}},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files"], "description": _FILE_ROOT_DESCRIPTION},
                "bucket": {"type": "string", "description": "Skill payload bucket — set ONLY when root=skill_payload; leave empty otherwise."},
                "skill_name": {"type": "string", "description": "Skill slug — set ONLY when root=skill_payload; leave empty otherwise."},
                "force": {"type": "boolean", "default": False, "description": "Confirm an intentional shrink (>30% smaller)."},
            }, "required": ["path"]},
        }, _edit_text, is_code_tool=True),
        ToolEntry("send_photo", {
            "name": "send_photo",
            "description": (
                "Send an image to this work's room (Presence-bound: local, not the place conversation). "
                "Preferred: use file_path to send a local file. "
                "Legacy: use image_base64 with raw base64 or __last_screenshot__. "
                "Use after browse_page(output='screenshot') or browser_action(action='screenshot')."
            ),
            "parameters": {"type": "object", "properties": {
                "file_path": {"type": "string", "description": "Local image path (preferred): relative to the active workspace, or absolute."},
                "image_base64": {"type": "string", "description": "Base64-encoded image data or __last_screenshot__"},
                "caption": {"type": "string", "description": "Optional caption for the photo"},
            }, "required": []},
        }, _send_photo),
        ToolEntry("send_video", {
            "name": "send_video",
            "description": "Send a local video file to this work's room (Presence-bound: local, not the place conversation), with an optional caption. Requires file_path.",
            "parameters": {"type": "object", "properties": {
                "file_path": {"type": "string", "description": "Local video path: relative to the active workspace, or absolute."},
                "caption": {"type": "string", "description": "Optional caption for the video"},
            }, "required": ["file_path"]},
        }, _send_video),
        ToolEntry("send_file", {
            "name": "send_file",
            "description": (
                "Send an arbitrary document/file to this work's room (Presence-bound: local, not the place conversation; e.g. a report, .md/.csv/.html, "
                "PDF, archive, or code file — anything that is not an image or video). "
                "Requires a local file_path; large files use a captured download reference. Deliver a finished file result "
                "the owner can download, rather than only describing it or sending a screenshot."
            ),
            "parameters": {"type": "object", "properties": {
                "file_path": {"type": "string", "description": "Local file path: relative to the active workspace, or absolute."},
                "caption": {"type": "string", "description": "Optional caption for the file"},
            }, "required": ["file_path"]},
        }, _send_file),
        ToolEntry("send_links", {
            "name": "send_links",
            "description": "Send one or more HTTP(S) links as prominent clickable buttons in this work's room (Presence-bound: local, not the place conversation). "
                           "A link may give `place` instead of `url`: `skill-sign-in/<skill>/<service>` opens that skill's card where the owner signs in to the service (no address, account or code goes into chat).",
            "parameters": {"type": "object", "properties": {
                "title": {"type": "string", "description": "Optional heading above the buttons"},
                "links": {"type": "array", "minItems": 1, "maxItems": _MAX_LINK_ACTIONS, "items": {
                    "type": "object", "properties": {
                        "label": {"type": "string"},
                        "url": {"type": "string"},
                        "place": {"type": "string"},
                    }, "required": ["label"]}},
            }, "required": ["links"]},
        }, _send_links),
        ToolEntry("show_card", copy.deepcopy(SHOW_CARD_TOOL_SCHEMA), _show_card,
                  # Owner-chat delivery like send_file; an app runs only in the opaque sandbox frame.
                  safety_policy="skip"),
        ToolEntry("search_code", {
            "name": "search_code",
            "description": (
                (
                'Search literal text (default) or regex under root/path. Returns root:file:line matches with context; '
                'long lines include a read_file range around the first match. Skips binaries, caches, vendor '
                'directories and files over 1MB. max_results bounds matches. Use query_code for definitions, callers, '
                'references or impact.'
            )
            ),
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "Search pattern (literal or regex)"},
                "path": {"type": "string", "default": ".", "description": "Subdirectory to search, relative to the selected root"},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files", "subagent_projects", "deliverables"], "description": _FILE_ROOT_DESCRIPTION},
                "bucket": {"type": "string", "description": "Required only for root=skill_payload."},
                "skill_name": {"type": "string", "description": "Required only for root=skill_payload."},
                "regex": {"type": "boolean", "default": False, "description": "Treat query as a regular expression"},
                "max_results": {"type": "integer", "default": 200, "description": "Maximum number of matches to return (max 200)"},
                "include": {"type": "string", "default": "", "description": "Basename glob, including brace alternatives (e.g. '*.py', '*.{js,css}'); applies on every backend"},
            }, "required": ["query"]},
        }, _code_search),
        # A fresh copy per catalog, as the inline literals are.
        ToolEntry("escalate", copy.deepcopy(ESCALATE_TOOL_SCHEMA), _escalate),
        ToolEntry("forward_to_worker", {
            "name": "forward_to_worker",
            "description": (
                "Write an addressed task-tree message into a running, queued or requested task's mailbox: a child "
                "or descendant of yours (delivered as the ancestor's message), any other task in your "
                "tree — your parent, a sibling, or any task sharing your root (delivered as a message "
                "from a peer task naming the relation — a contribution it weighs, never steering; relay "
                "is refused there), or any active independent root the host lists or a source-bound "
                "inline Presence turn (a message from an independent task). Presence observation gaps "
                "are disclosed, also when the Presence root is in your own tree; a write never "
                "proves a read. It is never labelled owner dialogue, files cannot be attached, the body "
                "is limited to 8000 chars (longer is refused, never truncated). The task can read it on its "
                "next mailbox check. If it ends before reading it, its result keeps it as unread mail. "
                "To wait for a reply without spending model rounds, call await_messages."
            ),
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string", "description": "ID of the running, queued or requested task to forward to"},
                "message": {"type": "string", "description": "Message text to forward (at most 8000 chars)"},
                "reply_to": REPLY_TO_SCHEMA,
                "relayed_from_task_id": {"type": "string", "description":
                    "Optional sibling/descendant task whose output this ancestor relays. "
                    "The recipient sees both peer and ancestor provenance."},
            }, "required": ["task_id", "message"]},
        }, _forward_to_worker),
    ]
