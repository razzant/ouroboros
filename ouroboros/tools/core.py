"""File/data tools plus code search and digest helpers."""

from __future__ import annotations

from ouroboros.tools.tool_result import ToolResult, completed_local_read, publish_no_effect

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
from typing import Dict, List

from ouroboros.project_facts import filter_out_project_store as _filter_out_project_store  # noqa: F401
from ouroboros.project_facts import project_store_access_block as _project_store_access_block
from ouroboros.protected_artifacts import block_reason_for_path
from ouroboros.tools.registry import ToolContext, ToolEntry, active_repo_dir_for  # noqa: F401
from ouroboros.tool_access import (
    ResolvedResourceBinding,
    build_resolved_resource_binding,  # noqa: F401
    decide_tool_access,  # noqa: F401
    active_tool_profile,  # noqa: F401
    normalize_root,  # noqa: F401
    normalize_runtime_data_path,  # noqa: F401
    path_is_relative_to, UserFilesPathBlockedError,
    user_files_path_block_reason,
)
from ouroboros.utils import truncate_within_limit
from ouroboros.contracts.task_constraint import normalize_task_constraint
from ouroboros.contracts.skill_payload_policy import (
    SKILL_OWNER_STATE_FILENAMES,  # noqa: F401
    SkillPayloadPathError,
    SkillPayloadTarget,
    decide_payload_short_form,
    is_skill_owner_state_target as _policy_is_skill_owner_state_target,  # noqa: F401
    resolve_skill_payload_target,
)
from ouroboros.tools.core_secret_paths import (  # noqa: F401
    _binding_skill_control_plane_path,
    _is_workspace_executor_control_state_path,
    is_restricted_subagent_profile,
    is_skill_control_plane_path,
    missing_payload_answer,
    new_skill_targets,
    tagged_refusal,
    write_block_reason,
)
from ouroboros.tools.edit_ops import (
    _EDIT_BATCH_ITEM_PROPERTIES, _EDIT_BATCH_ITEM_REQUIRED, _FILE_ROOT_DESCRIPTION, _FILE_ROOT_REF, _edit_batch,
)
from ouroboros.tools.git_repo_edit import (
    NonRepoWriteReceipt, _check_data_shrink_guard, _repo_write, record_self_authored_skill, resolved_root_line, shown_target,
)
from ouroboros.tools.core_file_tools import (  # noqa: F401
    _ListingFailure,
    _SKILL_OWNER_STATE_FILENAMES,
    _access_or_block,
    _coerce_line_window,
    _coerce_start_char,
    _direct_resource_binding,
    _is_cognitive_data_path,
    _is_skill_owner_state_target,
    _list_dir,
    _list_files,
    _list_user_files_dir,
    _profile_roots_hint,
    _read_file,
    _render_line_slice,
    _root_display_path,
    _runtime_data_read_check,
)
from ouroboros.delegate_reply import REPLY_TO_SCHEMA
from ouroboros.tools.core_task_mail import _forward_to_worker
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


def _data_skill_target(path: str, drive_root: pathlib.Path) -> SkillPayloadTarget | None:
    """The skill payload an explicit data-plane skills/<bucket>/<skill>/... path names, or None (the Safety
    routing of an ordinary runtime-data write asks this)."""
    try:
        return resolve_skill_payload_target(pathlib.Path(drive_root), path)
    except SkillPayloadPathError:
        return None


def _land_write_item(ctx: ToolContext, tracker: NonRepoWriteReceipt, binding: ResolvedResourceBinding,
                     path: str, body: str, former: str, *, append: bool) -> tuple[str, bool]:
    """One admitted item of a write outside the repository lanes: its result line and whether it stands. The line is
    empty when the shelf already held these exact bytes. A skill's payload also keeps an admitted repair's hash chain (an
    append drifts it exactly like an overwrite). ``former`` says where the file's former version was kept."""
    target = binding.target_path
    from ouroboros.skill_repair_admission import advance_repair_expected_hash, repair_write_cas_error

    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None)) if binding.skill_name else None
    repair = constraint if constraint and constraint.has_selected_skill else None
    if repair and (stale := repair_write_cas_error(binding.state_drive_root, repair, task_id=ctx.task_id, repair_task=True)):
        return stale, False
    if not tracker.land(target, body, append=append):
        return "", True
    if repair:
        advance_repair_expected_hash(binding.state_drive_root, repair, task_id=ctx.task_id)
    shown = shown_target(binding)
    kept = f"\n{former}" if former else ""
    result = (f"OK: appended to {shown} (+{len(body)} chars)" if append else f"OK: wrote {shown} ({len(body)} chars)") + kept
    if tracker.normalized != "user_files":
        return result, True
    line, stands = tracker.capture_user_file(target, path, result)
    return line if stands else line + kept, stands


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

    if mode in (None, ""):  # an omitted option
        mode = "overwrite"
    if mode not in ("overwrite", "append"):  # guessing here replaced a file the call meant to extend
        return publish_no_effect(ctx, argument_refusal(
            ctx, "TOOL_ARG_ERROR (write_file)",
            [f"mode={truncate_within_limit(repr(mode), 120)} is neither 'overwrite' (the default) nor 'append'"],
            effect="Nothing was written; repeat the call with one of the two."), tool_name="write_file")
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
            return publish_no_effect(ctx, refusal, tool_name="write_file")
    items = files or [{"path": path, "content": content}]
    lacking = [f"file {number} has no {key}" if isinstance(item.get(key), (str, type(None))) else f"file {number}: {key} must be a string"
               for number, item in enumerate(items, 1) for key in ("path", "content")
               if not isinstance(item.get(key), str) or key == "path" and not item[key].strip()]
    if lacking:  # an item written without its content emptied the file it named
        return publish_no_effect(ctx, argument_refusal(
            ctx, "TOOL_ARG_ERROR (write_file)", lacking,
            effect='Nothing was written; an empty file is content="".'), tool_name="write_file")
    try:
        binding_items = _resolved_binding if isinstance(_resolved_binding, tuple) else tuple(
            _direct_resource_binding(ctx, _resolved_binding, root=normalized, operation="write", path=str(item["path"]),
                                     bucket=bucket, skill_name=skill_name) for item in items)
    except Exception as exc:
        prefix = "SKILL_PAYLOAD_ARG_ERROR" if normalized == "skill_payload" else "WRITE_FILE_ERROR"
        return f"⚠️ {prefix}: {exc}"
    missing, began = missing_payload_answer(ctx, binding_items)
    refused = next((f"{reason.rstrip('.')} ({item['path']})" if files else reason for item, binding in zip(items, binding_items)
                    if (reason := write_block_reason(ctx, binding, item["path"]))), missing)
    if refused:  # a data-plane refusal keeps the code its readers know
        tag = "DATA_WRITE_BLOCKED" if normalized in {"runtime_data", "skill_payload"} else "WRITE_FILE_BLOCKED"
        return publish_no_effect(ctx, f"{tagged_refusal(tag, refused)} Nothing was written.", tool_name="write_file")
    notes += [began] if began else []
    if normalized in {"active_workspace", "system_repo"}:
        result = _repo_write(ctx, items, binding_items, mode=mode, force=force)
        return with_argument_notes(ctx, result, notes)
    append = mode == "append"
    from ouroboros.previous_versions import keep

    def shrinks(item: Dict[str, str], binding: ResolvedResourceBinding) -> str | None:
        """An overwrite that loses much of the file asks for force=true; an append can only grow it."""
        return None if append else _check_data_shrink_guard(binding.target_path, item["content"], force)

    refusals = [shrinks(item, binding) for item, binding in zip(items, binding_items)]
    former, refused = keep(ctx, () if append else [(binding, item["content"]) for item, binding, shrink
                                                   in zip(items, binding_items, refusals) if not shrink])
    if refused:
        return publish_no_effect(ctx, f"{refused} Nothing was written.", tool_name="write_file")
    begun = new_skill_targets(binding_items)
    tracker = NonRepoWriteReceipt(ctx, normalized, binding_items)
    results, faults, written = [], [], 0
    try:
        for number, (item, binding, shrink) in enumerate(zip(items, binding_items, refusals), 1):
            if len(items) > 1:  # an item before it, or another program meanwhile, may have written the file
                shrink = shrink or shrinks(item, binding)
            line, stands = (shrink, False) if shrink else _land_write_item(
                ctx, tracker, binding, item["path"], item["content"], former.get(binding.target_path, ""), append=append)
            (results if stands else faults).extend([line] if line else [])
            written += bool(line and stands)
            try:
                if stands and binding in begun:
                    record_self_authored_skill(ctx, binding, "write_file")
            except Exception as exc:  # the manifest itself stands
                faults.append(f"⚠️ FILE_WRITE_ERROR: {item['path']} WAS written but its authorship record failed: {exc}")
    except Exception as exc:  # the disk's answer, not a refusal of the call: it keeps the failure's own family
        faults.insert(0, f"⚠️ FILE_WRITE_ERROR on '{item['path']}': {type(exc).__name__}: {exc}")
        if later := [other["path"] for other in items[number:]]:
            faults[0] += f"\nNot attempted: {', '.join(later)}."
        faults[1:1] = [former[binding.target_path]] if binding.target_path in former else []
    # A failure speaks first and in its own words: they decide what kind of failure the call is, a batch's too.
    text = "\n".join([*faults, *results, *(resolved_root_line(binding_items, tracker.base) if written else [])])
    return with_argument_notes(ctx, tracker.publish(text, failed=bool(faults)), notes)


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
    if edits is None:
        if not isinstance(old_str, str) or not old_str or not isinstance(new_str, str):
            return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: old_str must be non-empty and new_str must be a string.", tool_name="edit_text")
        edits = [{"old_str": old_str, "new_str": new_str}]
    elif old_str is not None or new_str is not None:
        return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: use either edits or old_str/new_str, not both.", tool_name="edit_text")
    elif not isinstance(edits, list) or not edits:
        return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: edits must be a non-empty array.", tool_name="edit_text")
    elif any(not isinstance(item, dict) or "path" in item for item in edits):
        return publish_no_effect(ctx, "⚠️ EDIT_TEXT_ERROR: each edit must contain old_str/new_str/count only; path belongs to the call.", tool_name="edit_text")
    result = _edit_batch(
        ctx, [{"path": path, **item} for item in edits], root=root, bucket=bucket, skill_name=skill_name, force=force,
        _resolved_binding=tuple(_resolved_binding for _ in edits) if _resolved_binding else None, source_tool="edit_text",
    )
    if (root or "active_workspace") in {"active_workspace", "system_repo"} and not getattr(_resolved_binding, "skill_name", ""):
        ignored = decide_payload_short_form(
            bucket=bucket, skill_name=skill_name, path_text=path,
            repo_dir=pathlib.Path(ctx.repo_dir), drive_root=pathlib.Path(ctx.drive_root),
        ).ignored_reason
        if ignored:
            from ouroboros.tools.tool_result import append_published_text

            # The editor's typed receipt (its changed paths) stays paired with the returned text.
            result = append_published_text(ctx, result, f"\n⚠️ SKILL_SHORT_FORM_IGNORED: {ignored}.")
    return result


setattr(_edit_text, "_hidden_legacy_params", ("count",))
_MAX_SEARCH_RESULTS = 200
# Search file-skip helper and caps live in ouroboros.code_search_rg (the search
# module SSOT); imported with the historical private names used by call sites.
from ouroboros.code_search_rg import (  # noqa: E402
    MAX_SEARCH_FILES_SCANNED as _MAX_SEARCH_FILES_SCANNED,
    _search_wall_clock_sec,
    is_search_skippable as _is_search_skippable,  # noqa: F401 — re-exported for tests/call sites
    search_file_facts as _search_file_facts, Admitted, matches_include,
    DEADLINE_NOTE, MATCH_WINDOW_CHARS, UNWRITABLE_NAME, format_file_cap_note, match_window, search_text,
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
    search_root = binding.target_path
    outside_home_search = normalized == "user_files" and not path_is_relative_to(search_root, root_path)
    display_path = binding.target_path.relative_to(root_path).as_posix() if normalized in {"active_workspace", "system_repo"} else path
    display_search_path = f"{normalized}:{search_root}" if outside_home_search else _root_display_path(normalized, display_path)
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
    from ouroboros.task_source_views import (
        append_fallback_virtual_matches, archive_index_drives, has_virtual_source, logical_virtual_path, merge_virtual_search,
    )

    # A work root is searched by held descriptors only (``work_domain``): no service process opens its paths, so the
    # ripgrep path is the service's own roots' and a link is named, never followed.
    work = work_domain.is_work(search_root)
    search_kind = work_domain.kind(search_root) if work else ""
    import time as _time
    _search_t0 = _time.monotonic()  # start the wall-clock budget BEFORE the archive probe and rg, so a
    # subsequent fallback degradation shares ONE budget (not a fresh 2nd one).
    # Where saved sources are looked up; a path that is on disk needs no probe of them to be found.
    vroot = search_root if work else logical_virtual_path(ctx, binding, search_root)
    on_disk = not work and search_root.exists()
    index_drives = archive_index_drives(ctx, binding)
    virtual = not (work or on_disk) and has_virtual_source(
        vroot, index_drives=index_drives, deadline=_search_t0 + _search_wall_clock_sec())
    if not (search_kind not in ("", "missing") if work else (on_disk or virtual)):
        return f"⚠️ SEARCH_NOT_FOUND: path not found: {display_search_path}"
    protected_root_read_block = block_reason_for_path(
        ctx, search_root, "read_bytes", binding
    )
    if protected_root_read_block and (search_kind == "file" if work else search_root.is_file()):
        return protected_root_read_block
    root_resolved = work_domain.settle((search_root if search_root.is_dir() else search_root.parent) if outside_home_search else root_path)
    _rt_search_root = str(root_resolved) if normalized == "runtime_data" else ""
    # Filter receipt (D3, capinv-447): every file present under the search root
    # but excluded before reading is COUNTED by typed reason, so "No matches"
    # can honestly distinguish a clean empty result from a filtered one.
    search_drops: dict[str, int] = {}

    def _drop(reason: str) -> bool:
        search_drops[reason] = search_drops.get(reason, 0) + 1
        return False

    def _path_allowed_for_rg(fp: pathlib.Path, *, virtual: bool = False, size: int | None = None) -> bool | Admitted:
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
        skip, held = _search_file_facts(fp, virtual=virtual, size=size)
        return _drop(skip) if skip else Admitted(held)

    try:
        from ouroboros.code_search_rg import RgSearchResult, format_search_result, search_with_rg

        if not work and (search_root.is_dir() or (virtual and not search_root.is_file())):
            rg_res = (
                search_with_rg(
                    search_root, query, regex=bool(regex), include=include,
                    max_results=max_results, path_allowed=_path_allowed_for_rg, dropped=search_drops,
                )
                if search_root.is_dir() else RgSearchResult([], False, False, False, 0)
            )
            rg_res = merge_virtual_search(
                rg_res, search_root, query, regex=bool(regex), include=include, max_results=max_results,
                path_allowed=_path_allowed_for_rg, deadline=_search_t0 + _search_wall_clock_sec(),
                dropped=search_drops, logical_root=vroot, index_drives=index_drives,
            )
            return format_search_result(
                display_path=display_search_path, root_name=normalized,
                root_path=root_path, query=query, regex=bool(regex),
                max_results=max_results, result=rg_res, dropped=search_drops,
            )
    except (FileNotFoundError, RuntimeError, subprocess.SubprocessError, OSError) as e:
        # Degrade to the policy-aware Python scanner for rg absent, or failed with no
        # match held (OSError: wrong-arch/non-executable bundled rg -> 'Exec format
        # error'). MemoryError etc. still propagate rather than silently degrade.
        logging.getLogger(__name__).debug("search_code: ripgrep unavailable, using fallback: %s", e)

    try:
        if regex:
            pattern = re.compile(query)
        else:
            pattern = re.compile(re.escape(query))
    except re.error as e:
        return f"⚠️ SEARCH_ERROR: invalid regex: {e}"

    matches: List[str] = []
    files_searched = 0
    search_drops.clear()  # the fallback re-walks the tree; drop any partial rg counts
    unlisted: List[str] = []  # the folders this walk could not list: the search of archives counts none of them again
    truncated = False
    files_capped = False
    deadline_hit = False
    # search_code on a single FILE: os.walk yields nothing for a file path, which
    # would make the search a silent no-op. Feed the scanner a one-file "walk".
    if (search_kind == "file") if work else search_root.is_file():
        _walker = [(str(search_root.parent), [], [search_root.name])]
    else:
        _walker = () if virtual else (work_domain.walk if work else os.walk)(
            search_root, onerror=lambda error: unlisted.append(str(error.filename)) or _drop("unlisted_directories"))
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
            if _time.monotonic() > _search_deadline:  # one folder can hold the whole tree
                deadline_hit = True
                break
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

            if _skip := _search_file_facts(fp)[0]:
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
            shown_path = f"{normalized}:{fp}" if outside_home_search else _root_display_path(normalized, fp.relative_to(root_path).as_posix())

            # These lines are read_file's own (universal newlines, splitlines, code points).
            for lineno, line in enumerate(text.splitlines(), 1):
                if found := pattern.search(line):
                    if UNWRITABLE_NAME.search(shown_path):  # a real match, but the answer cannot hold its file's name
                        _drop("unwritable_names")
                        break
                    shown = line.rstrip() if len(line) <= MATCH_WINDOW_CHARS else match_window(
                        line, found.start(), found.end(), count=sum(1 for _ in pattern.finditer(line)),
                        read_line=lineno if decodable else 0)
                    matches.append(f"{shown_path}:{lineno}: {shown}")
                    if len(matches) >= max_results:
                        truncated = True
                        break
            if truncated:
                break
        if truncated or files_capped or deadline_hit:
            break
    virtual_file_capped = False
    if not work and not truncated and not files_capped and not deadline_hit:
        vf, truncated, virtual_file_capped, deadline_hit = append_fallback_virtual_matches(
            matches, search_root, root_path, lambda r: _root_display_path(normalized, r), query,
            regex=bool(regex), include=include, max_results=max_results,
            path_allowed=_path_allowed_for_rg, deadline=_search_deadline, dropped=search_drops,
            logical_root=vroot, index_drives=index_drives, unlisted=unlisted,
        )
        files_searched += vf

    # A deadline cutoff means even a "no matches" may be INCOMPLETE (parity with the rg
    # path's deadline signal) — never let a timed-out fallback read as authoritative empty.
    deadline_note = DEADLINE_NOTE if deadline_hit else ""
    protected_omitted = search_drops.get("protected_artifact", 0)
    # Filter receipt for the remaining ordinary exclusions (D3): oversized,
    # symlinks, excluded names, unreadable, policy-scoped — never silent.
    from ouroboros.code_search_rg import format_dropped_files_note

    other_dropped_note = format_dropped_files_note({
        key: count for key, count in search_drops.items()
        if key != "protected_artifact"
    })
    cap_note = format_file_cap_note(loose=files_capped, virtual=virtual_file_capped)
    if not matches:
        suffix = f" {protected_omitted} protected artifact file(s) omitted." if protected_omitted else ""
        return f"No matches found for {'regex' if regex else 'literal'} `{query}` in {display_search_path} ({files_searched} files searched).{suffix}{other_dropped_note}{cap_note}{deadline_note}"

    header = f"Found {len(matches)} match{'es' if len(matches) != 1 else ''} in {display_search_path} ({files_searched} files searched)"
    if cap_note:
        header += " —" + cap_note.rstrip(".")
    if truncated:
        header += f" — truncated at {max_results} results"
    if deadline_hit:
        header += " — stopped at the time budget (results may be incomplete)"
    if protected_omitted:
        header += f" — {protected_omitted} protected artifact file(s) omitted"
    if other_dropped_note:
        header += " —" + other_dropped_note.rstrip(".")
    return header + "\n\n" + "\n".join(matches)


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry("read_file", {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text file from a declared resource root (use max_lines/start_line for large files). "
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
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files", "subagent_projects", "deliverables"], "description": _FILE_ROOT_REF},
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
                "Create, overwrite or append UTF-8 files using path+content or files=[...]. "
                "Canonical output uses root=artifact_store, created lazily. "
                "Repo overwrites return a diff; check it. Invalid Python/JSON is blocked unless force=true. "
                "Use mode='append' for chunks. A person's own file keeps its former version when a task first changes it; "
                "the result names the copy (source_handles/previous_versions)."
            ),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "files": {"type": "array", "items": {"type": "object",
                    "properties": {k: dict(v) for k, v in _WRITE_FILE_ITEM_PROPERTIES.items()},
                    "required": list(_WRITE_FILE_ITEM_KEYS)}},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files"], "description": _FILE_ROOT_REF},
                "mode": {"type": "string", "enum": ["overwrite", "append"], "default": "overwrite"},
                "force": {"type": "boolean", "default": False, "description": "Confirm an intentional shrink (>30% smaller) or invalid Python/JSON."},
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
                "For several files use edit_batch or apply_patch; editor calls run one after another in call order."
            ),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "edits": {"type": "array", "minItems": 1, "items": {"type": "object",
                          "properties": {k: dict(v) for k, v in _EDIT_BATCH_ITEM_PROPERTIES.items() if k != "path"},
                          "required": [k for k in _EDIT_BATCH_ITEM_REQUIRED if k != "path"]}},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files"], "description": _FILE_ROOT_REF},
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
            "description": "Buttons in this room (Presence: local only): HTTP(S) link (url) or card (place: no URL, account or code). "
                           "Owner sign-in: skill-sign-in/<skill>/<service>. For mcp-server/<server> (mcp_<server>__<tool>): title the problem, label Open settings unless sign-in requested. Give steps for old clients.",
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
                'Search literal text (default) or regex under root/path. Returns root:file:line matching lines (read_file '
                'shows neighbours); long lines include a read_file range around the first match. Skips binaries, caches, '
                'vendor directories and files over 1MB. Use query_code for definitions, callers, references or impact.'
            )
            ),
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "Search pattern (literal or regex)"},
                "path": {"type": "string", "default": ".", "description": "Subdirectory to search, relative to the selected root"},
                "root": {"type": "string", "enum": ["active_workspace", "system_repo", "runtime_data", "task_drive", "skill_payload", "artifact_store", "user_files", "subagent_projects", "deliverables"], "description": _FILE_ROOT_REF},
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
