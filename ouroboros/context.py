"""Reads a task's sources once and builds its first request: system prompt, constitution, memory, skills and runtime
facts."""
from __future__ import annotations

from ouroboros.config import runtime_setting
from ouroboros.tool_access_reads import canonical_runtime_path, canonical_runtime_reader as _canonical_runtime_reader

import hashlib
import json
import logging
import os
import pathlib
import re
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.config import get_context_mode
from ouroboros.desktop_autostart import runtime_facts as desktop_runtime_facts
from ouroboros.stay_awake import unattended_fact
from ouroboros.context_budget import (
    LARGE_CONTEXT_SECTION_CHARS,
    SCRATCHPAD_SECTION_BUDGET_CHARS,
    WORLD_SECTION_BUDGET_CHARS,
)
from ouroboros.context_fit import (
    ContextCore as _ContextCore,
    ContextFitPlan,
    resolve_context_fit_route,
    ContextFitProjection as ContextFitProjection,
    build_context_fit_plan as _build_context_fit_plan,
    estimate_context_prompt_tokens as estimate_context_prompt_tokens,
)
from ouroboros.context_input_selection import (
    _declared_omissions,
    _explicit_self_body_docs_flag as _explicit_self_body_docs_flag,
    _validate_declared_input_task,
    declared_receipt_section,
    development_required,
    required_book_unavailable,
    wake_start_checkpoint,
)
from ouroboros.context_health import (
    _iter_recent_jsonl as _iter_recent_jsonl,
)
from ouroboros.context_health import (
    _STRAY_PROBE_CACHE as _STRAY_PROBE_CACHE,
)
from ouroboros.context_health import (
    _stray_server_note as _stray_server_note,
)
from ouroboros.context_health import (
    build_health_invariants as build_health_invariants,
)
from ouroboros.context_health import (
    safe_read as safe_read,
)
from ouroboros.contracts.task_contract import task_input_sources
from ouroboros.memory import Memory, render_scratchpad_markdown
from ouroboros.update_letter import official_update_projection  # contract: never raises
from ouroboros.i18n_memory import current_language as _ui_language_tag
from ouroboros.context_timing import section_spans, timed, timed_section
from ouroboros.utils import (
    get_git_info,
    read_text,
    safe_relpath,
    sha256_text,
    utc_now_iso,
)

log = logging.getLogger(__name__)
_LARGE_CONTEXT_SECTION_CHARS = LARGE_CONTEXT_SECTION_CHARS


def build_incoming_user_content(entry: Dict[str, Any], drive_root: Any, task_id: str, *, attachment_facts=None) -> Any:
    """Build only this delivery's images, never the task's historical manifest."""
    task = {**entry, "drive_root": drive_root, "id": task_id}
    if "attachment_manifest" in entry or "attachment_manifest_ref" in entry:
        task["attachment_images"] = entry.get("attachment_manifest") or []
        task["task_contract"] = {key: entry[key] for key in
                                 ("attachment_manifest", "attachment_manifest_ref") if key in entry}
    return build_user_content(task, attachment_facts=attachment_facts)


def build_user_content(task: Dict[str, Any], *, attachment_facts=None) -> Any:
    from ouroboros.presence_context import frame_presence_user_content
    from ouroboros.presence_message_facts import opening_told

    text = task.get("text", "")
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    host_fact = metadata.get("host_fact")
    if isinstance(host_fact, dict) and host_fact.get("kind") == "call_open":
        text = "[Host fact: a live call opened; not the owner's words]\n\n" + str(text or "")
    from ouroboros.dialogue_provenance import admission_note, agent_note_heading
    if note := admission_note(task):
        text = agent_note_heading(note["author"], address=note["row_address"], origin=note.get("origin")) + "\n" + str(text or "")
        if (task.get("admission_author") or {}).get("late_report_ref") and (source := metadata.get("_late_result_origin")):
            text = (f"[Host: Local reply to a request from task {source}. Consider it here; the letter grants no "
                    "permission to act or to contact the sender. Reply to my human only if useful.]\n\n" + text)
    told = opening_told(task, text)
    text = told or text
    author = metadata.get("objective_author")
    # Text a task drafted, the Schedules API supplied or the host composed for a press: never my human's words.
    if isinstance(author, dict) and author.get("kind") in {"task", "schedule_api", "ui_control"}:
        from ouroboros.owner_words import objective_author_line

        text = (f"[OBJECTIVE_AUTHOR] The objective below was {objective_author_line({'objective_author': author})}. "
                "My human's words keep their own source. [/OBJECTIVE_AUTHOR]\n\n" + str(text or ""))
    from ouroboros.dialogue_provenance import declared_author
    from ouroboros.peer_letters import is_letter_root, letter_objective

    letter, agent = metadata.get("peer_letter"), declared_author(metadata, key="letter_author")
    if agent and is_letter_root(metadata, str(task.get("id") or "")):  # the letter's own root, never what it starts
        text = letter_objective(task.get("drive_root"), letter, agent, text)
    image_b64 = task.get("image_base64")
    if not image_b64 and task.get("image_source_ref"):
        # A prestart Pause has original input, but no checkpointed transcript.
        # Resolve and verify its durable source through the same owner as other
        # task inputs, then use the unchanged inline-image preparation path.
        import base64
        from ouroboros.artifacts import read_actor_source_bytes

        raw = read_actor_source_bytes(task["drive_root"], str(task["id"]), task["image_source_ref"])
        image_b64 = base64.b64encode(raw).decode("ascii")
    attachment_image_blocks = (_build_attachment_image_blocks(task) if attachment_facts is None
                               else _build_attachment_image_blocks(task, facts=attachment_facts))

    if not image_b64 and not attachment_image_blocks:
        return frame_presence_user_content(task, text or "(empty message)")

    if image_b64:
        # Backward-compat: the legacy single-image path (screenshots, desktop chat
        # before staging) still folds its caption into the lead text block.
        image_caption = "" if told else task.get("image_caption", "")
        combined_text = "\n".join(part for part in (image_caption, text if text != image_caption else "") if part) or "Analyze the screenshot"
        import base64
        from ouroboros.image_preparation import prepare_image_bytes, retain_original
        content: List[Dict[str, Any]] = [{"type": "text", "text": combined_text}]
        try:
            raw = base64.b64decode(image_b64, validate=True)
        except ValueError:
            raw = None
            content.append({"type": "text", "text": "Image pixels unavailable: the inline image is not valid base64."})
        if raw is not None:
            source_path = ""
            if task.get("drive_root"):
                try:  # a failed copy loses the re-view address, not this turn's pixels
                    source_path = str(retain_original(pathlib.Path(task["drive_root"]) / "uploads" / "views",
                                                      raw, "inline.image"))
                except OSError:
                    log.warning("inline image original was not retained", exc_info=True)
            original = f" Original: {source_path}" if source_path else ""
            try:
                prepared = prepare_image_bytes(raw, max_bytes=8 * 1024 * 1024)
            except ValueError as exc:
                content.append({"type": "text", "text": f"Image pixels unavailable: {exc}.{original}"})
            else:
                if prepared.note or original:
                    content.append({"type": "text", "text": (prepared.note + original).strip()})
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:{prepared.mime};base64,{base64.b64encode(prepared.data).decode('ascii')}"},
                    # a label, never my human's words: those stand in the text above, and are no description of it
                    "_caption": "[image: sent with this message" + (f"; original: {source_path}]" if source_path else "]"),
                    "_source_path": source_path})
    else:
        content = [{"type": "text", "text": text or "(empty message)"}]
    content.extend(attachment_image_blocks)
    return frame_presence_user_content(task, content)


def _first_user_content(task: Dict[str, Any], env: Any, *, attachment_facts=None) -> Any:
    """A task's first input, its staged images read from the drive its actor runs on. A row on the canonical drive may
    record no ``drive_root`` (promotion's and Continue's do not: assignment and terminal files read that field as a
    fork), so the actor's own ``env.drive_root`` names the store its inputs were staged in."""
    from ouroboros.chat_uploads import attachment_delivery_block
    from ouroboros.owner_quiz import late_answer_ref, resolved_late_quiz

    contract = task.get("task_contract") or {}
    if "inherited_attachment_paths" in contract:
        from ouroboros.artifacts import render_attachment_lines

        lines = render_attachment_lines(contract)
        task = {**task, "attachment_manifest": contract.get("attachment_manifest", []), "attachment_images": []}
        if lines:
            task["text"] = f"{task.get('text', '')}\n\n[ATTACHMENTS]\n{lines}\n[END_ATTACHMENTS]"
    content = build_user_content(task if task.get("drive_root") else {**task, "drive_root": env.drive_root},
                                 attachment_facts=attachment_facts)
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    late = None if metadata.get("schedule_id") else late_answer_ref(metadata.get("late_answer"))
    # A late answer's card frame already names each file never received (``quiz_answer_frame``): one renderer.
    framed = bool(late) and resolved_late_quiz(task.get("drive_root") or env.drive_root, late).get("state") == "answered"
    fact = "" if framed else attachment_delivery_block(task.get("attachment_manifest"))
    if not fact:
        return content
    if isinstance(content, list):
        return [*content, {"type": "text", "text": fact}]
    return f"{content}\n\n{fact}" if task.get("text") or (metadata.get("origin_message_snapshot") or {}).keys() & {"input", "message_facts"} else fact


def _build_attachment_image_blocks(task: Dict[str, Any], *, facts=None) -> List[Dict[str, Any]]:
    """Native image blocks for staged attachment images (v6.52.0, P1).

    Each entry in ``task['attachment_images']`` is a staged manifest record
    ({root, relpath, mime, is_image, label}); resolve its relpath under the task
    artifact store, base64-encode it, and emit a text+image_url pair in the SAME
    shape ``_view_image`` uses. At most MAX_LIVE_IMAGE_BLOCKS images are injected
    live; each further one is named in its place with the path that opens it.
    Never raises — a per-file error skips just that image."""
    entries = task.get("attachment_manifest") or task.get("attachment_images")
    drive_root, task_id = task.get("drive_root"), task.get("id")
    if not drive_root or not task_id:
        return []
    contract = task.get("task_contract") or task
    if "attachment_manifest_ref" in contract:
        from ouroboros.artifacts import resolve_attachment_manifest
        try:
            entries = resolve_attachment_manifest(drive_root, str(task_id), contract)
        except (OSError, ValueError, TypeError) as exc:
            if facts is not None:
                facts['manifest_unavailable'] = True
            return [{"type": "text", "text": f"Attachment source unavailable: {exc}. The inline rows are not the complete input set."}]
    if not isinstance(entries, list):
        return []
    if facts is not None:
        facts['manifest_items'] = len(entries)
        facts['manifest_path_only'] = sum(isinstance(row, dict) and (not row.get('is_image') or bool(row.get('path_only')))
                                          for row in entries)
    import base64 as _b64
    from hashlib import sha256

    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.attachment_access import assembled_files
    from ouroboros.context_assembly_trace import AttachmentSelection
    from ouroboros.context_budget import MAX_LIVE_IMAGE_BLOCKS
    from ouroboros.context_images import PAST_LIMIT, image_placeholder
    from ouroboros.image_preparation import prepare_image_bytes

    selection = AttachmentSelection(facts)
    try:
        artifact_dir = task_artifact_dir_path(drive_root, str(task_id), create=False)
    except Exception:
        log.debug("attachment image blocks: bad task artifact dir", exc_info=True)
        return []
    blocks: List[Dict[str, Any]] = []
    injected = 0
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not entry.get("is_image") or entry.get("path_only"):
            media = _attachment_media_block(entry, artifact_dir, task) if isinstance(entry, dict) else None
            selection.record(index, "media_original" if media else
                             "not_selected_as_image" if isinstance(entry, dict) else "unreadable_entry")
            blocks.extend([media] if media else [])
            continue
        relpath = str(entry.get("relpath") or "").strip()
        if not relpath:
            selection.record(index, "missing_source")
            continue
        label = str(entry.get("label") or pathlib.Path(relpath).name).strip()
        failure = "unreadable_source"
        try:
            img_path = (artifact_dir / relpath).resolve(strict=False)
            if not img_path.is_relative_to(artifact_dir.resolve()) or (artifact_dir / relpath).is_symlink():
                failure = "invalid_source"
                raise ValueError("image path escapes its staged artifact owner")
            size = img_path.stat().st_size  # a file that is gone is told below, never promised
            if injected >= MAX_LIVE_IMAGE_BLOCKS:
                selection.record(index, "image_count_limit")
                blocks.append(image_placeholder({"_caption": label, "_source_path": str(img_path), "_evicted_image": PAST_LIMIT}))
                continue
            # Keep the existing admission budget; exceeding it is visible while
            # the complete original remains accessible through the manifest.
            if size > 8 * 1024 * 1024:
                failure = "image_byte_limit"
                raise ValueError("image exceeds the 8 MiB automatic attachment read budget")
            raw = img_path.read_bytes()
            source_sha = sha256(raw).hexdigest()
            if entry.get("sha256") and source_sha != entry["sha256"]:
                failure = "source_identity_changed"
                raise ValueError("staged image no longer matches its captured identity")
            failure = "image_preparation_failed"
            prepared = prepare_image_bytes(raw, max_bytes=8 * 1024 * 1024)
            mime = prepared.mime
            b64 = _b64.b64encode(prepared.data).decode("ascii")
        except (OSError, ValueError) as exc:
            selection.record(index, failure)
            blocks.append({"type": "text", "text":
                           f"[image: {label}] Pixels unavailable: {exc}. Original: artifact_store/{relpath}."})
            continue
        caption = f"[image: {label}; original: {img_path}" + (f"; {prepared.note}]" if prepared.note else "]")
        blocks.append({"type": "text", "text": caption})
        blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
            "_caption": caption,
            "_source_path": str(img_path),
            "_source_sha256": source_sha,
            "_attachment_image": "recovered" if prepared.recovered else "prepared" if prepared.data != raw else "original",
        })
        injected += 1
        selection.record(index, "prepared_pixels")
    if facts is not None:
        facts['manifest_pixels'] = injected
        facts['_files'] = assembled_files(task, entries, blocks, facts, artifact_dir, decisions=selection.decisions)
    return blocks


def _attachment_media_block(entry: Dict[str, Any], artifact_dir: pathlib.Path, task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A staged original's path, digest and admitted recipient, never its bytes. Beside the recipient this input goes to
    (``route``), the word of the copy's own acceptance, which lets a part cut from it be read and sends nothing."""
    relpath = str(entry.get("relpath") or "").strip()
    if entry.get("path_only") or entry.get("status", "staged") != "staged" or not relpath:
        return None
    from ouroboros.tools.vision_media import ADMITTED_ROUTE_KEY, MEDIA_REF_KEY, attachment_reference
    from ouroboros.tools.vision_media_recipient import ADMITTED_TO_KEY

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    admitted = metadata.get(ADMITTED_ROUTE_KEY) or task.get(ADMITTED_ROUTE_KEY)

    label = str(entry.get("label") or pathlib.Path(relpath).name).strip()
    try:
        path = (artifact_dir / relpath).resolve(strict=True)
        if not path.is_relative_to(artifact_dir.resolve()) or (artifact_dir / relpath).is_symlink():
            raise ValueError("the original escapes its staged artifact owner")
        block = attachment_reference(path, label, str(entry.get("sha256") or ""), admitted, entry.get("size"))
        if block and MEDIA_REF_KEY in block and entry.get(ADMITTED_TO_KEY):
            block[MEDIA_REF_KEY][ADMITTED_TO_KEY] = entry[ADMITTED_TO_KEY]
        return block
    except OSError:
        return None  # an unreadable file of unknown kind stays a manifest row, as before
    except ValueError as exc:
        return {"type": "text", "text": f"[attachment: {label}] Original unavailable: {exc}. artifact_store/{relpath}."}


def _scheduled_tasks_digest(env: Any, task: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The schedule digest; a Presence caller's (the tool's own caller rule) holds only its own follow-ups (#1589)."""
    from datetime import datetime, timezone
    from ouroboros.dialogue_provenance import presence_task_binding
    from supervisor.queue_schedules import presence_promise_store
    from supervisor.schedule_view import digest
    data = schedule_store_fact(env)
    if "unavailable" in data:
        return data
    binding = presence_task_binding(task or {})
    return digest((data if binding is None else presence_promise_store(data, binding))["tasks"],
                  datetime.now(timezone.utc))


_OWNER_CLIENT_NOTE = (
    "Client surface that SENT this message (distinct from server runtime_env.presentation): "
    "browser fields and captured_at are client-reported (channel is caller-declared on /api/tasks); "
    "received_at is host-stamped; interface_size is read-only."
)


def _owner_message_facts(metadata: dict, *, program_source: str = "") -> dict:
    """Project the sender's citation and sending surface from ingress metadata for the model."""
    from ouroboros.client_surface import owner_client_fact

    facts = {}
    reply = metadata.get("reply_reference")
    if isinstance(reply, dict) and reply:
        from ouroboros.chat_references import stored_reply
        facts["reply_to"] = ({"address": reply["address"], "program_source": program_source}
                             if program_source and reply.get("address") else stored_reply(reply))
        if reply.get("excerpt") and not program_source:
            facts["reply_excerpt_note"] = (
                "excerpt is the sender's client-reported rendered selection in the addressed message, supplied as a citation."
            )
    # This is also the mailbox's projection. metadata.source can name a scheduler or skill,
    # so only explicit observations/stamps from the producer identify the sending surface.
    surface = owner_client_fact(metadata)
    if surface:
        facts["owner_client"] = dict(surface)
        facts["owner_client_note"] = _OWNER_CLIENT_NOTE
    return facts


# The runtime section's fact builders live in ouroboros/context_runtime_facts.py
# (extracted at this module's size ceiling); re-exported here because the section
# builder below and the tests that monkeypatch these names address them on THIS
# surface.
from ouroboros.context_runtime_facts import (  # noqa: E402,F401 — re-exported public surface
    _context_clock_note,
    snapshot_labelled,
    _delegation_capability_fact,
    _project_room_fact,
    _queue_context_fact,
    _runtime_budget_info,
    task_execution_clock_fact,
    task_schedule_fact,
    schedule_store_fact,
    body_facts,
    storage_fact,
)


def _task_authority_projection(env: Any, task: Dict[str, Any], owner_rows: Any = None) -> Dict[str, Any]:
    """Exact active task/origin/plan authority, before route-specific fitting; ``owner_rows``: the rows of my human's
    words this request's view printed (``project_main_task_authority``)."""
    canonical_root = pathlib.Path(
        task.get("budget_drive_root") or getattr(env, "budget_drive_root", None) or env.drive_root
    )
    from ouroboros.main_context_authority import project_main_task_authority

    projection = project_main_task_authority(task, owner_rows=owner_rows)
    task_id = str(task.get("id") or "").strip()
    if not task_id:
        return projection
    source = {
        "tool": "get_task_result",
        "arguments": {"task_id": task_id, "include_authority": True},
    }
    try:
        # One plan authority: the task's plan record (and any earlier-schema waves it still
        # holds) as review history; capture moves it into the resident review index.
        from ouroboros.task_results import current_plan_review_wave, load_plan_review_state
        from ouroboros.review_history_view import current_plan_history
        from types import SimpleNamespace

        state = load_plan_review_state(canonical_root, task_id)
        history, operative = current_plan_history(SimpleNamespace(drive_root=canonical_root, task_id=task_id), state=state)
        legacy = bool(state.get("waves") or state.get("current_attempt") or state.get("legacy_v1"))
        if legacy or history.get("rounds") or history.get("decision_rows") or history.get("gaps") or operative:
            wave = current_plan_review_wave(state)
            projection["plan_review_authority"] = {
                **({"current_attempt": state.get("current_attempt") or {},
                    "current_wave": {key: wave[key] for key in (
                        "cycle_index", "request_fingerprint", "spec_hash", "aggregate", "closed", "paid",
                        "custody_pending", "wave_artifact") if key in wave} if wave is not None else None} if legacy else {}),
                "dispute_history": history, "operative_subject": operative,
                **({"legacy_v1_projection": state.get("legacy_v1_projection") or {},
                    "waves_omitted": int(state.get("waves_omitted") or 0)} if legacy else {}),
                "source": source,
            }
    except Exception as exc:
        from ouroboros.tools.plan_review_artifacts import plan_review_source_gap

        projection["plan_review_authority"] = plan_review_source_gap(task_id, exc, source=source)
    from ouroboros.review_history import review_dispute_history

    # The task's one change dispute (owner 6A): every record of this exact task, whatever checkout or task-drive
    # copy it reviewed, found cold in the ledger index as well as through the attempt rows.
    history = review_dispute_history(drive_root=canonical_root, repo_root=None, task_id=task_id,
                                     attempts_root=env.drive_root, discover=True)
    if history.get("rounds") or history.get("gaps"):
        projection["commit_review_authority"] = [{"repo_root": "", "dispute_history": history}]
    return projection


_CANONICAL_TEXTS = {"identity": "memory/identity.md", "deep_review": "memory/deep_review.md"}


def _readers_of(ctx: Any, canonical_root: pathlib.Path, shown: Tuple[str, ...]) -> Dict[str, Dict[str, str]]:
    """This actor's reader of each canonical text the shared block showed and named by role only (``shown``)."""
    readers = {name: _canonical_runtime_reader(ctx, canonical_root, _CANONICAL_TEXTS[name]) for name in shown}
    return {"canonical_readers": readers} if readers else {}


@timed_section("runtime")
def build_runtime_section(env: Any, task: Dict[str, Any], *, ctx: Any = None, scheduled_tasks_digest_out: Optional[Dict[str, Any]] = None,
                          captured_at: str = "", supplementary_messages_out: Optional[List[Dict[str, Any]]] = None,
                          canonical_readers: Tuple[str, ...] = (), owner_rows: Any = None,
                          budget_capture: Optional[dict] = None) -> str:
    declared = task_input_sources(task) == "declared"
    canonical_root = pathlib.Path(task.get("budget_drive_root") or getattr(env, "budget_drive_root", None) or env.drive_root)
    try:
        git_branch, git_sha = get_git_info(env.repo_dir)
    except Exception:
        log.debug("Failed to get git info for context", exc_info=True)
        git_branch, git_sha = "unknown", "unknown"

    budget_info = _runtime_budget_info(env, task, ctx)

    try:
        from ouroboros.config import get_runtime_mode
        runtime_mode = get_runtime_mode()
    except Exception:
        runtime_mode = os.environ.get("OUROBOROS_RUNTIME_MODE", "advanced")
    # A wake and a root consciousness started carry a per-task mode cap (Act/Observe = light) that the dispatcher
    # enforces: this uncached block names the mode the turn runs in; the prefix shared with Main never does (В31=B).
    from ouroboros.consciousness_authority import (
        effective_runtime_mode, is_consciousness_origin, is_observe_origin, task_mode_capped_light)

    observes = is_observe_origin(task.get("metadata"))  # narrower still: ``consciousness_authority`` refuses the rest by name
    if is_consciousness_origin(task.get("metadata")):
        runtime_mode = effective_runtime_mode(str(runtime_mode or ""), task.get("metadata"))
    runtime_data = {
        "context_captured_at": captured_at or utc_now_iso(),
        "clock_note": _context_clock_note(task),
        "repo_dir": str(env.repo_dir),
        "drive_root": str(env.drive_root),
        "git_head": git_sha,
        "git_branch": git_branch,
        "runtime_mode": runtime_mode,
        "task": {
            "id": task.get("id"),
            "type": task.get("type"),
            "root_task_id": task.get("root_task_id"),
            "deadline_at": task.get("deadline_at"),
            **{key: task[key] for key in (  # what a task has not (a root's parent, a child's drive) is not named
                "parent_task_id", "session_id", "actor_id", "delegation_role", "memory_mode", "drive_root", "child_drive_root",
                "budget_drive_root", "allowed_resources", "context") if task.get(key) is not None},
            **task_execution_clock_fact(task, ctx),
            **task_schedule_fact(task),
        },
        # Host shell/lifecycle, not the sender's per-message `owner_client`.
        # Launcher-exported presentation is absent on web/headless processes.
        "runtime_env": {
            "presentation": os.environ.get("OUROBOROS_PRESENTATION", "").strip() or "web",
            "platform": sys.platform,
            **desktop_runtime_facts(),
            "unattended": unattended_fact(),
        },
        # The interface language my human chose for this install (OUROBOROS_UI_LANGUAGE):
        # the chrome, the task rows and Telegram render in it; "chosen": false means the
        # English source renders because no choice was made. One fact, captured once per
        # attempt — the live readers (gateway, Telegram) follow a change at once, this
        # block at the next attempt.
        "ui_language": {"tag": _ui_language_tag() or "en", "chosen": bool(_ui_language_tag())},
    }
    # The owner's effort range as this task started (snapshot), and whether it bounds my own
    # requests (every mode but Cyber Pro): the fact behind schedule_subagent(effort=…).
    from ouroboros.runtime_mode_policy import effort_range_binds
    from ouroboros.settings_scales import effort_range

    runtime_data["effort_range"] = {**effort_range(), "binds": effort_range_binds(task.get("metadata"))}
    # What Ouroboros owns on disk and its body's dated facts: facts, no threshold.
    runtime_data.update(body_facts(canonical_root, observed_at=runtime_data["context_captured_at"]))
    runtime_data.update(_task_authority_projection(env, task, owner_rows), **_readers_of(ctx, canonical_root, canonical_readers))
    from ouroboros.chat_references import reply_target
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
    from ouroboros.memory_view import view_role

    _meta, helper = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}, view_role(task) in DELEGATED_FOCUS_ROLES
    reply = _meta.get("reply_reference")
    target = reply_target(canonical_root, reply)
    if supplementary_messages_out is not None:
        from ouroboros.main_context_authority import late_answer_notes_message, predecessor_notes_message
        from ouroboros.review_history_view import capture_review_history_messages

        runtime_data, supplemental = capture_review_history_messages(runtime_data, task_id=str(task.get("id") or ""),
                                                                     drive_root=canonical_root, actor=ctx)
        # The predecessor mind's notes are the first row after the assignment, then a late answer's
        # asker's, as information only (neither is a declared input).
        notes = [] if declared else [row for row in (predecessor_notes_message(task, drive_root=canonical_root),
                                                     late_answer_notes_message(task, drive_root=canonical_root)) if row]
        supplementary_messages_out.extend([*notes, *supplemental])
        from ouroboros.context_budget import OWNER_REPLY_CITATION_KEY, REPLY_CITATION_KIND, bound_host_row
        from ouroboros.dialogue_provenance import program_reply_text
        from ouroboros.reply_source import owner_opening, reply_source_text, source_reader

        source = program_reply_text(target, root=canonical_root, room=task.get("chat_id"),
                                    owner_row=_fresh_reply_owner(task, _meta, canonical_root)
                                    if target.get("program_source") == "late_result" else None)
        if not source and isinstance(reply, dict) and reply.get("attachment_failures") and not reply.get("excerpt"):
            source = reply_source_text(target, reader=source_reader(ctx, target, getattr(ctx, "current_chat_id", None)))
        if source:  # my human's opening keeps it through folds (``reply_source``)
            supplementary_messages_out.append(bound_host_row(REPLY_CITATION_KIND, source, extra={
                OWNER_REPLY_CITATION_KEY: owner_opening(ctx, _meta)}))
    if declared:
        runtime_data["task_constraint"] = task.get("task_constraint") or getattr(ctx, "task_constraint", {})
    runtime_data["operational_reality_rule"] = (
        "Authoritative over stale paths, tools or capability assumptions in task text "
        "(use task_contract, [ATTACHMENTS], disabled_tools, filesystem roots and queue here). "
        "queue and official_update are stamped snapshots, not live checks."
    )
    if str(task.get("workspace_root") or "").strip():
        from ouroboros.tool_access import in_installed_package

        runtime_data["active_workspace"] = {
            "workspace_root": str(task.get("workspace_root") or ""),
            "workspace_mode": str(task.get("workspace_mode") or ""),
            "memory_mode": str(task.get("memory_mode") or ""),
            "rule": (
                "File/process tools default to the active workspace; explicit typed root/cwd "
                "targets other roots. " + (
                    "system_repo is the installed package, read-only: its installer owns it, and a change to my own "
                    "code needs a separate source checkout; " if in_installed_package(ctx or env) else
                    "Project focus keeps top-level tools: self-review/commit tools remain available for system_repo; "
                ) + "export external-project changes as artifacts."
            ),
        }
    if str(runtime_mode).lower() == "light":
        runtime_data["runtime_mode_rule"] = (
            "light forbids Ouroboros repo mutation and control-plane edits; with file tools Observe writes its own task_drive "
            "and artifact_store only, and memory and project notes keep their own tools." if observes else
            "light forbids Ouroboros repo mutation and control-plane edits, not user files: "
            "use user_files, artifact_store, task_drive, process outputs=[...], and "
            "skill_payload only for explicit scoped skill-payload work/repair (never runtime_data/uploads)."
        )
    try:
        from ouroboros.search_routes import resolve_web_search_route
        from ouroboros.config import get_allow_mutative_subagents
        from ouroboros.contracts.task_constraint import VALID_WRITE_SURFACES
        from ouroboros.tool_access_roots import task_tool_profile
        from ouroboros.tools.control_delegation import check_delegation_admission
        from ouroboros.workspace_copies import workspace_copy_source_is_system

        copy_source_is_system = workspace_copy_source_is_system(ctx or env, str(task.get("workspace_root") or ""))
        # No writer is offered where this work's own frozen rights refuse every call for one: an Observe wake (whatever the
        # toggle says), a read-only helper, no delegation right or depth left. The room's switch is live and said elsewhere.
        starts_no_writer = (observes or task_tool_profile(task) == "local_readonly_subagent" or not check_delegation_admission(
            dict(task.get("task_contract") or {}).get("delegation_budget")).ok)
        refused = (VALID_WRITE_SURFACES if starts_no_writer else
                   {"self_worktree"} if copy_source_is_system and task_mode_capped_light(task.get("metadata")) else ())
        runtime_data["capabilities"] = {
            "allow_mutative_subagents": bool(get_allow_mutative_subagents()),
            "mutative_subagent_surfaces": sorted(
                s for s in VALID_WRITE_SURFACES
                if s not in refused and get_allow_mutative_subagents(s, source_is_system_repo=copy_source_is_system)
            ),
            "web_search_backend": runtime_setting("OUROBOROS_WEBSEARCH_BACKEND", "auto"),
            "web_search_route": resolve_web_search_route(),
            "main_web_search": {
                "mode": runtime_setting("OUROBOROS_MAIN_WEB_SEARCH", "off"),
                "engine": runtime_setting("OUROBOROS_MAIN_WEB_SEARCH_ENGINE", "auto"),
            },
            "note": (
                "mutative_subagent_surfaces: what this work may schedule of self_worktree (another folder can differ), "
                "external_workspace, genesis; a start still checks target, limits and room. "
                "Check it before declining acting subagents."
            ),
        }
        # B4-lite: honestly-labeled HISTORY, never live health. Own nested
        # fail-soft inside the helper: a failure there must
        # never drop the whole capabilities digest above.
        _delegation_fact = None if declared else _delegation_capability_fact()
        if _delegation_fact is not None:
            runtime_data["capabilities"]["delegation"] = _delegation_fact
        if ctx is not None:
            from ouroboros.tool_access import filesystem_affordance_map

            runtime_data["capabilities"]["filesystem"] = filesystem_affordance_map(
                ctx,
                runtime_mode=str(runtime_mode or ""),
            )
            # v6.57.0 (1.6): a delegated child sees its OWN effective tool profile
            # (shell/writable roots/lane) up front. The lane is the one dispatch
            # resolved; a fallback to the REQUEST would name an unresolved strength.
            try:
                if helper:
                    from ouroboros.tool_access import active_tool_profile, summarize_subagent_profile

                    runtime_data["capabilities"]["self_profile"] = summarize_subagent_profile(
                        active_tool_profile(ctx),
                        effective_lane=str(task.get("effective_model_lane") or ""),
                    )
            except Exception:
                log.debug("Failed to build subagent self_profile summary", exc_info=True)
    except Exception:
        log.debug("Failed to build capability digest for context", exc_info=True)
    try:
        runtime_data["queue"] = _queue_context_fact(task)
    except Exception:
        log.debug("Failed to build queue digest for context", exc_info=True)
    if budget_info:
        runtime_data["budget"] = budget_info
    schedule_digest = None if declared else _scheduled_tasks_digest(env, task)
    if schedule_digest:
        runtime_data["scheduled_tasks"] = schedule_digest
        if scheduled_tasks_digest_out is not None:
            scheduled_tasks_digest_out.update(schedule_digest)
    # Surface running tasks so a busy-chat turn can steer instead of duplicating it.
    if ctx is not None and not helper:  # a helper has no verb that takes a handle
        from ouroboros.owner_citation import opening_address
        from ouroboros.owner_relay import held_owner_messages
        runtime_data["owner_quote_handles"] = list(dict.fromkeys([*held_owner_messages(ctx), *opening_address(ctx)]))
    runtime_data.update(_owner_message_facts(_meta, program_source=target.get("program_source", "")))
    _current_chat = _meta.get("current_chat") if isinstance(_meta.get("current_chat"), dict) else None
    if not helper:  # its own work stands in its assignment and in the notes of its tree
        from ouroboros.live_works import context_present
        runtime_data["live_works_present"] = context_present(env, task)
    if not declared and _current_chat and (_current_chat.get("running_tasks") or _current_chat.get("addressable_root_tasks")):
        runtime_data["current_chat"] = _current_chat
        runtime_data["current_chat_rule"] = (
            "addressable_root_tasks are live/pending roots in this chat (steer via tell_task, "
            "or handle here / start_task; a project room defaults to itself)."
        )
    # Host facts identify live work and recorded results independently of the spawn tool.
    for _routing_key in (
        "main_routing_manifest", "project_routing_manifest", "project_last_task_result",
    ):
        _routing_fact = _meta.get(_routing_key)
        if not declared and isinstance(_routing_fact, dict) and _routing_fact:
            runtime_data[_routing_key] = _routing_fact
    _routing_contract = (
        _meta.get("routing_contract")
        if isinstance(_meta.get("routing_contract"), dict)
        else None
    )
    if not declared and _routing_contract:
        # Host-built facts and choices, not model-authored routing state.  Keeping
        # the compact contract beside the manifest closes the former split where
        # server.py computed both but the decision model could see neither.
        runtime_data["routing_contract"] = _routing_contract
    _room_fact = None if declared else _project_room_fact(canonical_root, env.repo_dir, task, ctx)
    if _room_fact:
        runtime_data["project_room"] = _room_fact
    # v6.60.0 answer protocol (quiz 16b, C+B): the FINAL ANSWER marker doctrine moved
    # OUT of SYSTEM.md into a per-task contract field. Only a task whose contract
    # declares answer_protocol="final_answer_line" (bench adapters, exact-match
    # consumers) sees the instruction; ordinary chat/self tasks never do. The latch +
    # extractor machinery stays unconditional (harmless without a marker).
    try:
        _contract = task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {}
        if not _contract:
            _meta_c = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
            _contract = _meta_c.get("task_contract") if isinstance(_meta_c.get("task_contract"), dict) else {}
        if str(_contract.get("answer_protocol") or "").strip() == "final_answer_line":
            runtime_data["answer_protocol"] = {
                "protocol": "final_answer_line",
                "rule": (
                    "Machine-extracted deliverable: end your FINAL message with `FINAL ANSWER: <answer>` "
                    "in the exact requested format (no extra units/prose unless asked). If genuinely "
                    "ambiguous, you may precede it with `CANDIDATES:` and `- <candidate> — <why/when>` "
                    "lines for review. `best_effort` and `blocked_with_evidence` are ledger metadata, "
                    "never the answer: even if blocked, put your best-supported actual answer on the FINAL ANSWER line."
                ),
            }
    except Exception:
        log.debug("Failed to inject answer_protocol rule", exc_info=True)
    if not declared:
        runtime_data["official_update"] = official_update_projection(git_sha)
        from ouroboros.context_first_hour import setup_fact  # how this install began and our first exchange: facts
        runtime_data["setup"] = setup_fact(canonical_root, env.repo_dir)
        from ouroboros import body_candidate

        # Absent when none exists, so an ordinary Runtime block stays byte-identical.
        if candidates := body_candidate.context_fact(str(task.get("root_task_id") or task.get("id") or "")):
            runtime_data["body_candidates"] = candidates
    try:  # the tree's holds bind a declared-input helper too, which is not shown its notes
        from ouroboros.task_tree_ledger import TREE_NOTES_HEADING, tree_ledger_tail
        _root_id = str(task.get("root_task_id") or task.get("id") or "")
        from ouroboros.tool_access import canonical_data_root
        _tree_root = canonical_data_root(ctx) if ctx is not None else canonical_root.resolve(strict=False)
        notes, binds = tree_ledger_tail(_root_id, limit=40, data_root=_tree_root) if _root_id else ((), ())
    except Exception:  # what is not known of them never reads as what it was
        log.debug("Failed to inject task-tree ledger digest", exc_info=True)
        notes, binds = (), (f"unread at {runtime_data['context_captured_at']}",)
    coordination = "" if declared or not notes else TREE_NOTES_HEADING + "\n".join(notes)
    runtime = runtime_host_section(runtime_data, coordination, binds=binds, notes=notes if coordination else ())
    if budget_capture is not None and "delegation" in runtime_data.get("capabilities", {}):
        reference = {k: v for k, v in runtime_data["capabilities"].items() if k != "delegation"}
        budget_capture["baseline_runtime"] = runtime_host_section({**runtime_data, "capabilities": reference},
                                                                  coordination, binds=binds, notes=runtime.notes)
    return runtime


def _fresh_reply_owner(task: dict, metadata: dict, root: Any) -> Any:
    """Only a direct turn's accepted source row can supply a new owner selection of a late letter."""
    from ouroboros.dialogue_provenance import admission_note
    from ouroboros.owner_relay import quotable_owner_row
    from ouroboros.project_dialogue import owner_message_ref_is_valid, resolve_owner_message_source
    from ouroboros.store import StoreError

    ref = metadata.get("origin_message_ref") or task.get("origin_message_ref")
    if not (task.get("_is_direct_chat") and not admission_note(task)
            and owner_message_ref_is_valid(ref) and ref.get("row_sha256")):
        return None
    try:
        row = resolve_owner_message_source(root, ref)
        return row if row and row.get("direction") == "in" and quotable_owner_row(row, root) else None
    except (OSError, StoreError, ValueError):
        return None


from ouroboros.context_sections import (  # noqa: E402,F401 — existing public builder surface
    build_knowledge_sections, knowledge_navigation_sections, _build_registry_section,
    _build_installed_skills_section, _drive_state_section, runtime_host_section,
    _SHARED_UNDERSTANDING_GAP,
)
from ouroboros.context_sections import revision_line  # noqa: E402
from ouroboros.section_floor import HostSection, capture_sections, labelled_section, report_text  # noqa: E402


_SECTION_BUDGETS = {"scratchpad": SCRATCHPAD_SECTION_BUDGET_CHARS, "identity": 80_000, "registry": 30_000,
                    "world": WORLD_SECTION_BUDGET_CHARS}


def _warn_if_over_budget(name: str, content: str) -> None:
    budget = _SECTION_BUDGETS.get(name)
    if budget and len(content) > budget:
        log.warning("Context section '%s' exceeds budget: %d chars > %d", name, len(content), budget)


def _scratchpad_for_context(memory: "Memory", ctx: Any = None, *, read_only: bool = False) -> Tuple[str, str]:
    """``(source, body)``: the whole working memory, rendered from its canonical blocks.

    The scratchpad is tier-0 core (``context_layout.TIER0_ALWAYS_FULL``): no build drops a
    block for age or size (#918); a window too small for the core is ``memory_floor``'s
    measured fact. Blocks render through the writer's own ``render_scratchpad_markdown``, so a
    projection a failed regeneration left stale never hides an active block. With no blocks
    (none yet, or a flat pre-block scratchpad) the file itself is the section; blocks that could
    not be read leave their last rendering, named as that. The fold journal's reader is
    qualified for ``ctx``, the focus reading this section.
    """
    gap = ""
    try:  # a plain read of the atomically replaced canonical file does not create the writer's lock sidecar
        blocks = (memory._read_scratchpad_blocks_unlocked(memory.scratchpad_blocks_path(), strict=True) if read_only
                  else memory.load_scratchpad_blocks(strict=True))
    except (OSError, ValueError) as exc:
        if read_only:
            raise
        log.warning("The scratchpad's blocks could not be read; its last rendering stands in", exc_info=True)
        blocks, gap = [], (f"⚠️ memory/scratchpad_blocks.json could not be read at this start ({type(exc).__name__}): below stands "
                           "its rendered copy, which may be behind it or empty. The journal holds each note as it was written: "
                           f"{memory.scratchpad_journal_reader(ctx)}.\n\n")
    if not blocks:
        flat = read_text(memory.scratchpad_path()) if read_only else memory.load_scratchpad()
        return "memory/scratchpad.md", gap + flat
    return "memory/scratchpad_blocks.json", render_scratchpad_markdown(
        blocks, journal_pointer=memory.journal_path().exists(), journal_reader=memory.scratchpad_journal_reader(ctx))


def build_memory_sections(memory: Memory, partition: str = "all", *, include_scratchpad: bool = True,
                          ctx: Any = None, runtime_reader: bool = False, read_only: bool = False) -> List[str]:
    """Identity and WORLD (stable: the request puts WORLD in the changing block after its declared head), the
    scratchpad (volatile); my story and rooms are ``memory_view``'s. ``runtime_reader``: the request whose Runtime
    context carries this actor's ``canonical_readers`` names identity's reader by that role; any other text keeps the
    reader itself."""
    sections = []

    include_stable = partition in {"all", "stable"}
    include_volatile = partition in {"all", "volatile"}

    if include_volatile and include_scratchpad:
        source, scratchpad_body = _scratchpad_for_context(memory, ctx, read_only=read_only)
        _warn_if_over_budget("scratchpad", scratchpad_body)  # a log line only: the section is never cut
        sections.append(HostSection("scratchpad", f"## Scratchpad (from `{source}`, already loaded)\n\n" + scratchpad_body))

    if include_stable:
        identity_raw = memory.identity_path().read_bytes().decode("utf-8") if read_only else memory.load_identity()
        _warn_if_over_budget("identity", identity_raw)
        # The reader's spelling is the actor's (relative on the canonical drive, absolute on a fork): in a request it
        # rides the Runtime context (``canonical_readers``), so this shared section is one text on every drive.
        reader = ("`canonical_readers.identity` in the Runtime context" if runtime_reader
                  else _canonical_runtime_reader(ctx, memory.drive_root, "memory/identity.md"))
        sections.append(HostSection("identity", f"## Identity (already loaded from `{memory.identity_path()}`; the "
                                   "revision under it is update_identity's expected_revision)\n"
                                   f"Source reader: {reader}\n\n" + identity_raw + revision_line(
                                       "identity", identity_raw, sha256_text(identity_raw))))
        world_file = memory.load_world_profile()
        if world_file.strip():
            # The map loads whole; oversize is the mind's to compact (detail to knowledge).
            _warn_if_over_budget("world", world_file)
            path = canonical_runtime_path(ctx, memory.drive_root, "memory/WORLD.md")  # C carries it: the actor's own
            sections.append(_world_section(world_file, path))

    if partition == "all":
        registry_path = memory.drive_root / "memory" / "registry.md"
        if registry_path.exists():
            registry_text = read_text(registry_path)
            if registry_text.strip():
                _warn_if_over_budget("registry", registry_text)
                sections.append("## Memory Registry\n\n" + registry_text)

    return sections


def _world_section(world_file: str, path: str = "memory/WORLD.md") -> HostSection:
    """WORLD.md whole, exactly as stored, with its revision; its own heading map is the operative view (line ranges
    into the canonical file, ``path`` as this actor names it: absolute on a fork), which says it is partial."""
    from ouroboros.context_layout import generate_doc_nav_map

    reader = f"read_file(root='runtime_data', path={path!r}, start_line=A, max_lines=N)"
    revision = sha256_text(world_file)
    full = ("## My World (from `memory/WORLD.md` — already loaded; the measured block refreshes at startup, "
            "the rest is mine to keep current with update_world; compact, detail in knowledge)\n\n" + world_file
            + revision_line("map", world_file, revision))
    headings = generate_doc_nav_map(world_file, title="My World", rel_path="memory/WORLD.md",
                                    instructions=False).split("\n", 2)[2]  # below its own title line
    return HostSection("world", full, f"## My World (from `memory/WORLD.md`; a partial view: its headings only)\n\n"
                                      f"{headings}\n\nIts line ranges read with {reader}; the whole map, before an "
                                      f"edit: memory_read(source='world', version='{revision}').")


def build_recent_sections(memory: Memory, env: Any, task_id: str = "") -> List[str]:
    """My own recent process: this task's windows.

    Conversations are not here: the current room's open conversation, its task facts
    and the other live rooms are the memory view's (``memory_view.render_room``).
    Earlier versions' post-task reflection logs stay at their sources for their
    readers (``journal_read(source='reflections')``, ``read_file``); no context
    renders them. The supervisor's journal reaches the mind as the Runtime
    section's ``vitals`` (boot, stalls, the busy minute), not as a section.
    """
    # Each task reads ITS OWN newest rows through a bounded window (#131): a
    # global tail filtered afterwards handed every task whatever share of the
    # shared suffix it happened to occupy (Memory.recent_activity_sections).
    return list(memory.recent_activity_sections(task_id))


def _actor_reads(ctx: Any, task: Any, root: str, path: str) -> bool:
    """Whether this actor's own ``read_file`` would open ``root:path`` as asked. Not where its task contract
    disables the tool (``registry_guards._disabled_tools``: refused at dispatch whether or not the schema is shown).
    A Presence turn under its binding's capability ceiling reads it where the ceiling grants ``read_file`` with its
    ``path`` left to the caller and its ``root`` left to it or fixed to this one (a bound argument reads what the
    host fixed, whatever address is asked) and the read path's own admission admits the address
    (``core_file_tools.read_admission``). An actor whose reader cannot be told counts as having none."""
    try:
        from types import SimpleNamespace

        from ouroboros.contracts.task_contract import canonical_tool_name
        from ouroboros.presence_authority import presence_ceiling_from_context
        from ouroboros.tools.registry_guards import _disabled_tools

        task = task if isinstance(task, dict) else {}
        actor = ctx if ctx is not None else SimpleNamespace(task_metadata=task, task_contract=task.get("task_contract"))
        if "read_file" in _disabled_tools(actor):
            return False
        if (ceiling := presence_ceiling_from_context(ctx)) is None:
            return True
        from ouroboros.tools.core_file_tools import read_admission

        grant = next((grant for grant in ceiling.tool_grants if canonical_tool_name(grant.name) == "read_file"), None)
        fixed = {str(binding.argument_path[0]): binding for binding in grant.bindings if binding.argument_path} if grant else {}
        return (grant is not None and "path" not in fixed and read_admission(ctx, root, path)[2] is None
                and ("root" not in fixed or (fixed["root"].source, fixed["root"].static_value) == ("static", root)))
    except Exception:
        log.debug("actor's reader unreadable; it is told of none", exc_info=True)
        return False


def _section_root_for(env: Any, ctx: Any, task: Any = None) -> str:
    """Where relocated host sections are retained; empty when this actor could not read them back.

    A section-floor pointer is a ``read_file(root='artifact_store', ...)`` of a retained capture. An actor whose
    contract disables ``read_file``, and a Presence turn whose capability ceiling does not grant the tool or admits
    no read of the artifact store's retained captures, would be pointed at a source it cannot resolve, so its host
    sections stay whole instead (BIBLE P1: a disclosure names a resolvable source), the Body Map among them, all but
    the optional attachments (``memory_floor.OPTIONAL_STEPS``): short of room, one keeps its heading, named
    unavailable to this actor, with no path to read.
    """
    retained = "source_handles/context_checkpoints/host-section.md"
    return str(env.drive_root) if _actor_reads(ctx, task, "artifact_store", retained) else ""


def _manuals_readable(ctx: Any, task: Any = None) -> bool:
    """Whether this actor can follow the Body Map's addresses with ``read_file`` as the Map's reader line says: a
    Presence ceiling that grants the tool admits exactly the addresses the Map names
    (``presence_authority.presence_ceiling_allows_binding``). Otherwise the Map says so instead of naming a call
    that would be refused or answered with another file."""
    from ouroboros.reference_books import BOOK_ENTRYPOINTS

    return _actor_reads(ctx, task, "system_repo", BOOK_ENTRYPOINTS["architecture"])


def _connections(tool_registry: Any, task: Dict[str, Any], voice: bool = False, light: bool = False) -> Tuple[str, str]:
    """This actor's connections map (``tool_connections``): Low/Max form, then Nano form; ``light``: ``connection_views``."""
    if tool_registry is None:
        return "", ""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    helper = str(task.get("delegation_role") or metadata.get("delegation_role") or "") == "subagent"
    try:
        from ouroboros.tool_connections import connection_views

        if light:  # the two maps of ``start_frames.TOOL_FRAMES``
            return tuple(connection_views(tool_registry, helper=named, light=True)[0] for named in (False, True))
        return connection_views(tool_registry, helper=helper, voice=voice)
    except Exception as exc:
        log.warning("Failed to build the connections map", exc_info=True)
        text = (f"## Connections\n\nThe connections map could not be built ({type(exc).__name__}; its cause is in "
                "the log); list_available_tools lists every tool I can call.")
        return text, text


_BASE_PROMPT_PATH = "prompts/SYSTEM.md"
_NOT_LOADED = {  # what stands in the place of a governing text that is missing, blank or not read
    _BASE_PROMPT_PATH: "You are Ouroboros. Your base prompt could not be loaded. "
                       "read_file(root='system_repo', path='prompts/SYSTEM.md') reads it where you have that tool.",
    "BIBLE.md": "I could not load BIBLE.md, my constitution, at this start: its rules hold, they are only not before me here. "
                "read_file(root='system_repo', path='BIBLE.md') reads it where I have that tool."}


def _read_governance_source(env: Any, path: str) -> Tuple[str, Optional[Tuple[str, str, int, str]]]:
    """Read a governance file once, keeping the witness of that exact capture for the send seal.

    The witness is ``(path, file SHA-256, normalized length, normalized SHA-256)``
    (``model_send_seal._file_trace``). One that is missing, blank or cannot be read or
    decoded has none, and the capture says so in its place (``_NOT_LOADED``).
    """
    try:
        raw = env.repo_path(path).read_bytes()
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except (OSError, UnicodeError) as exc:
        log.warning("Governance source %s could not be read (%s)", path, type(exc).__name__)
        return _NOT_LOADED[path], None
    if not text.strip():
        log.warning("Governance source %s is blank", path)
        return _NOT_LOADED[path], None
    return text, (path, hashlib.sha256(raw).hexdigest(), len(text),
                  hashlib.sha256(text.encode("utf-8")).hexdigest())


def _canonical_memory(env: Any, memory: Memory, task: Dict[str, Any]) -> Tuple[pathlib.Path, Memory]:
    """``(canonical root, its Memory)``: the root whose identity, dialogue and memory a start reads.

    A fork is an execution boundary, not a second mind.  Keep the agent's
    writable Memory object task-local, but capture identity/dialogue from the
    already-existing canonical budget root for promoted roots and subagents.
    """
    canonical_root = pathlib.Path(
        task.get("budget_drive_root")
        or getattr(env, "budget_drive_root", None)
        or memory.drive_root
    )
    context_memory = (
        memory
        if canonical_root.resolve(strict=False) == memory.drive_root.resolve(strict=False)
        else Memory(drive_root=canonical_root, repo_dir=memory.repo_dir)
    )
    return canonical_root, context_memory


def _capture_context_core(
    env: Any,
    memory: Memory,
    task: Dict[str, Any],
    review_context_builder: Optional[Any],
    ctx: Any,
    tool_registry: Any = None,
    connections: Optional[Tuple[str, str]] = None,
    *, budget_capture: Optional[dict] = None,
) -> _ContextCore:
    """Read each context source once before producing route-specific views (``connections``: already read)."""
    declared = task_input_sources(task) == "declared"
    connections = _connections(tool_registry, task) if connections is None else connections
    if declared:
        _validate_declared_input_task(task)
    captured_at = utc_now_iso()  # one capture instant for the runtime fact and every snapshot label
    supplementary_messages: List[Dict[str, Any]] = []
    base_prompt, base_prompt_source = _read_governance_source(env, _BASE_PROMPT_PATH)
    bible_md, bible_source = _read_governance_source(env, "BIBLE.md")
    from ouroboros import reference_books

    # One resident Body Map for every mode and focus, rendered once from both books' sources (BIBLE P1). The
    # manuals behind it are read on demand; only a task's own requirement sends the whole handbook (section_floor).
    required = development_required(task)
    books, book_gaps, body_map, body_map_parts, development_md = reference_books.capture_context_books(
        env.repo_dir, read_bytes=lambda path: env.repo_path(path).read_bytes(),
        manuals_readable=lambda: _manuals_readable(ctx, task), development_required=required)
    from ouroboros.context_layout import task_design_navigation

    # DESIGN follows the selected body, not document names or task prose. Capture its
    # bible once, ahead of fitting in any mode; its root belongs after the shared cache prefix.
    design_ctx = ctx if ctx is not None else SimpleNamespace(
        repo_dir=env.repo_dir, system_repo_dir=getattr(env, "system_repo_dir", None),
        serving_repo_dir=getattr(env, "serving_repo_dir", None),
        drive_root=env.drive_root, budget_drive_root=getattr(env, "budget_drive_root", None),
        workspace_root=task.get("workspace_root"), workspace_mode=task.get("workspace_mode", ""),
        task_metadata=task.get("metadata") or task, project_id=task.get("project_id", ""),
        is_direct_chat=bool(task.get("_is_direct_chat")),
    )
    design_nav = task_design_navigation(design_ctx, task)

    canonical_root, context_memory = _canonical_memory(env, memory, task)
    if budget_capture is None:
        context_memory.ensure_files()
    context_env = SimpleNamespace(
        repo_dir=env.repo_dir,
        drive_root=canonical_root,
        budget_drive_root=canonical_root,
        branch_dev=getattr(env, "branch_dev", "ouroboros"),
        repo_path=env.repo_path, task=task,  # whose context this is (``_drive_state_section``: a wake's own facts)
        drive_path=lambda rel: (canonical_root / safe_relpath(rel)).resolve(),
    )

    from ouroboros.context_sections import helper_navigation_sections  # this builder's own read, not a facade name
    from ouroboros.dialogue_provenance import admission_note
    from ouroboros.project_facts import resolve_project_id

    task_metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    is_child = declared or str(task.get("delegation_role") or task_metadata.get("delegation_role") or "") == "subagent"
    # My memory view: one spec by role, its facts read once from the canonical root
    # (the one chronicle activation happens here); rendered per mode by the fit plan.
    # A declared request draws the role's view without the story and the parent's room;
    # the rest it withholds (identity, WORLD, health, registry, skills, review continuity)
    # is gated below and named in its receipt (``declared_receipt_section``).
    if not is_child and budget_capture is None:  # where this view begins to be told later (``return_facts``)
        from ouroboros.return_facts import reach

        seen = reach(canonical_root)
    owner_rows: List[Dict[str, Any]] = []  # the rows its block of my human's words prints, for the brief beside it
    view_spec, view = _capture_memory_view(task, canonical_root, ctx, declared=declared, rendered=owner_rows,
                                           budget_capture=budget_capture)

    transport = task_metadata.get("execution_transport")
    live_call = isinstance(transport, dict) and transport.get("kind") == "live_conversation"
    semi_stable_parts, subagent_catalog = [], None
    try:
        from ouroboros.subagent_runtime import current_model_visible_subagent_catalog, subagent_catalog_section

        if budget_capture is not None:
            subagent_catalog = budget_capture["subagent_catalog"]
        else:
            subagent_catalog = (current_model_visible_subagent_catalog(local_facts=True) if live_call
                                else current_model_visible_subagent_catalog())
        if subagent_catalog:
            semi_stable_parts.append(subagent_catalog_section(subagent_catalog))
    except Exception:
        log.debug("Failed to build Available subagents catalog", exc_info=True)
    review_activity: List[str] = []  # each seat's price and last review: the changing part's, never B's
    try:
        from ouroboros.subagent_runtime import review_facts_block

        review_options = ({"settings_override": budget_capture["settings"], "publish_prices": False}
                          if budget_capture is not None else {})
        semi_stable_parts.append(timed("review_facts", review_facts_block, activity_out=review_activity, **review_options))
        if budget_capture is not None:
            reference_activity: List[str] = []
            budget_capture["baseline_review"] = review_facts_block(activity_out=reference_activity, reference=True,
                                                                 **review_options)
            budget_capture["baseline_review_activity"] = "\n\n".join(reference_activity)
    except Exception as exc:
        if budget_capture is not None:
            raise ValueError("Review facts could not be captured") from exc
        log.warning("Failed to build the Review block", exc_info=True)
    memory_read_options = {} if budget_capture is None else {"read_only": True}
    stable_memory = [] if declared else build_memory_sections(context_memory, partition="stable", ctx=ctx,
                                                              runtime_reader=True, **memory_read_options)
    # WORLD's measured block is dated at every startup: the map, whole with its revision, rides the changing block
    # after its declared head (the dynamic sections, never the head the local lanes keep), so a restart on another
    # day leaves the shared block and the local system message byte for byte (#3231).
    world = [part for part in stable_memory if getattr(part, "section_id", "") == "world"]
    semi_stable_parts.extend(part for part in stable_memory if getattr(part, "section_id", "") != "world")
    shown_readers = ("identity",) if stable_memory else ()  # what B names by role: Runtime ``canonical_readers``
    from ouroboros.skill_catalogue import always_in_context_section, discover_context_skills
    skills = [] if declared else timed("installed_skills", discover_context_skills, canonical_root)  # and the catalog below
    if always_on := always_in_context_section(skills or [], canonical_root):  # a failure (empty, or None) is no skills here
        semi_stable_parts.append(HostSection("always_on_skills", always_on))  # skills the request carries (max_room_fact)
    from ouroboros.safety_config import owner_rules_section, organization_rules_section, _owner_rules
    if budget_capture is None:
        semi_stable_parts.append(report_text(owner_rules_section(), "owner_rules"))  # the Supervisor's read
    else:
        semi_stable_parts.append(HostSection("owner_rules", _owner_rules(False, settings=budget_capture["settings"])))
        semi_stable_parts.append(HostSection("organization_rules", organization_rules_section().removeprefix("\n\n")))
    # Knowledge leads the changing block (its edits never cost the cached story) and rides whole
    # only where the view holds it; a child or nanny starts with its outline (every note by address
    # and title) and meets the whole index with its first accepted delegation (delegation_knowledge_index).
    # A helper holds the heads its carried situation names claim (none without them); a declared one holds none.
    from ouroboros import held_notes
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
    from ouroboros.memory_view_events import carried_names, situation_names

    project_id = resolve_project_id(task)
    held_resume = getattr(ctx, "_held_note_capture", None)
    helper = view_spec.role in DELEGATED_FOCUS_ROLES
    names = (carried_names(task) or ()) if helper else situation_names(task, view_spec.room_id)
    global_knowledge = ({"bodies": {}, "names": names, "gaps": [], "opens": held_notes.room_opening(env, view, task)}
                        if held_resume is None and not declared else {})
    if budget_capture is not None:
        global_knowledge.update(publication=budget_capture["knowledge_stamp"], read_only=True)
    head_parts = (build_knowledge_sections(context_env, project_id=project_id, global_capture=global_knowledge,
                                           held_capture=held_resume)
                  if view_spec.knowledge else
                  helper_navigation_sections(canonical_root, project_id, global_capture=global_knowledge))
    if design_nav:
        head_parts.append(design_nav)
    # The overview stays first (``held_notes.continuation_capture``); WORLD rides the dynamic part below, not this head.

    if not is_child:
        deep_review = _deep_review_pointer(context_env.drive_path("memory/deep_review.md"),
                                           lambda: "`canonical_readers.deep_review` in the Runtime context")
        if deep_review:
            semi_stable_parts.append(deep_review)
            shown_readers += ("deep_review",)

    semi_stable_text = "\n\n".join(semi_stable_parts)

    from ouroboros.tool_access_roots import RoomFolderUnavailable
    from ouroboros.tools.tool_resolution import active_repo_dir_for
    try:
        active_root = str(active_repo_dir_for(ctx)) if ctx is not None else ""
    except RoomFolderUnavailable:  # Runtime carries the warning; Health has no default target.
        active_root = ""
    # Same attempt normalization as terminal-wake acknowledgement.
    from ouroboros.delegate_supervision import _attempt_key
    attempt_key = _attempt_key(ctx if ctx is not None else SimpleNamespace(task_attempt=task.get("_attempt")))
    health_section = "" if declared else build_health_invariants(
        context_env, task_id=str(task.get("id") or ""), active_root=active_root, attempt_key=attempt_key)
    # A shelf that could not be listed names no omission (its outline names the gap); it is never listed twice.
    omitted = held_notes.claimed_topics(canonical_root, names, global_knowledge.get("inventory", ())) if declared else ()
    dynamic_parts = [*world]  # WORLD rides the changing block after its declared head, never the local system message
    governed = bool(base_prompt_source and bible_source)
    dynamic_parts += ([declared_receipt_section(task, omitted, governed=governed)] if declared else
                      [report_text(health_section, "health")] if health_section else [])
    if budget_capture is None:
        dynamic_parts.extend(report_text(text, "review_activity") for text in review_activity)
    else:
        dynamic_parts.append(HostSection("review_activity", "\n\n".join(review_activity)))
    try:
        from ouroboros.subagent_runtime import review_records_block, subagent_supervision_fact_line
        from ouroboros.subagent_metrics import fact_line
        dynamic_parts.extend(report_text(text, family) for family, text in (
            ("review_records", timed("review_records", review_records_block, drive_root=canonical_root, task_id=str(task.get("id") or ""))),
            ("helper_facts", subagent_supervision_fact_line(task, ctx=ctx, catalog=subagent_catalog)),
            ("helper_facts", fact_line(task, drive_root=canonical_root))) if text)
    except Exception:
        log.warning("Failed to build the Review records block", exc_info=True)
    if not declared:
        dynamic_parts.extend(build_memory_sections(context_memory, partition="volatile",
                                                   include_scratchpad=not is_child, ctx=ctx, **memory_read_options))
    registry = "" if declared else _build_registry_section(context_env, **memory_read_options)
    if registry:
        dynamic_parts.append(registry)
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    bound = normalize_task_constraint(task.get("task_constraint") or getattr(ctx, "task_constraint", None))
    avail_fn = getattr(tool_registry, "available_tools", None)
    can_search_skills = bool(callable(avail_fn) and "skill_search" in set(avail_fn()))
    installed_skills = "" if declared else _build_installed_skills_section(
        context_env, skills=skills, first_view=ctx,
        selected_skill=bound.skill_name if bound and bound.has_selected_skill else "",
        include_available_sources=can_search_skills)
    if installed_skills:
        dynamic_parts.append(installed_skills)
    if budget_capture is not None:
        from ouroboros.skill_catalogue import SkillDiscoveryFailure, select_context_skills

        if isinstance(skills, SkillDiscoveryFailure) or getattr(skills, "gaps", ()):
            raise OSError("Skill catalogue is not readable")
        baseline_skills = select_context_skills(skills, budget_capture["baseline_names"])
        budget_capture["baseline_skills"] = _build_installed_skills_section(context_env, skills=baseline_skills,
                                                                           include_available_sources=can_search_skills)
        budget_capture["baseline_instructions"] = always_in_context_section(
            select_context_skills(baseline_skills, {"anti-slop"}), canonical_root)
    dynamic_parts.extend([
        *([] if declared else [labelled_section(_drive_state_section(context_env),
                                                lambda text: snapshot_labelled(text, captured_at))]),
        build_runtime_section(env, task, ctx=ctx, captured_at=captured_at, supplementary_messages_out=supplementary_messages,
                              canonical_readers=shown_readers, owner_rows=owner_rows, budget_capture=budget_capture),
    ])

    if str(task.get("type") or "") == "evolution":
        from ouroboros.improvement_backlog import authored_backlog_text

        dynamic_parts.append("## Improvement Backlog (authored; context only, not a work order)\n\n"
                             + authored_backlog_text(canonical_root))

    review_section = ""
    if review_context_builder is not None and not declared:
        try:
            review_section = review_context_builder() or ""
            if not isinstance(review_section, HostSection):
                review_section = str(review_section).strip()
        except Exception:
            log.debug("Failed to build review continuity section", exc_info=True)
    if review_section:
        dynamic_parts.append(review_section)
    elif not declared:  # shared review history is a declared request's named omission
        try:
            from ouroboros.context_sections import review_status_host_section
            from ouroboros.review_state import load_state
            advisory_section = review_status_host_section(load_state(canonical_root), pathlib.Path(env.repo_dir),
                                                          canonical_root, execution_root=pathlib.Path(env.drive_root))
            if advisory_section:
                dynamic_parts.append(advisory_section)
        except Exception:
            log.debug("Failed to build advisory review status section", exc_info=True)

    if is_child:
        if not declared:  # the role line lists what this child's view loaded; a declared request has its receipt
            from ouroboros.memory_view import working_sources_line

            dynamic_parts.append(working_sources_line(view_spec, view, governed=governed))
        # A child keeps its own process memory too (owner decision 2026-09-22):
        # its execution drive holds exactly its worker rows, progress is canonical.
        own_drive = memory if context_memory is not memory else None
        recent = context_memory.recent_activity_sections(str(task.get("id") or ""), own_drive=own_drive)
    else:
        # A detached meter has no task history; a blank id would read across tasks.
        recent = build_recent_sections(context_memory, env, task_id=task.get("id", "")) if budget_capture is None else ()
    dynamic_parts.extend(labelled_section(section, lambda text: snapshot_labelled(text, captured_at))
                         if isinstance(section, HostSection) else snapshot_labelled(section, captured_at)
                         for section in recent)
    if presence_section := _capture_presence_section(env, task, task_metadata, canonical_root):
        dynamic_parts.append(presence_section)
    if not is_child and budget_capture is None:  # the facts beside my human's word that started this turn
        from ouroboros.own_time_seed import offer_section  # and, once, the seed an older install never wrote
        from ouroboros.return_facts import heard_word, turn_sections

        word = heard_word(task, canonical_root)
        dynamic_parts.extend([*turn_sections(task, canonical_root, ctx, seen=seen, word=word),
                              *offer_section(task, view_spec, canonical_root, word)])
    held = held_notes.turn_sections(canonical_root, task, view_spec, global_knowledge, ctx=ctx)
    dynamic_parts.extend([*held, held_notes.HELPER_NOTE] if held and helper else held)

    attachment_facts: dict = {}
    return _ContextCore(
        base_prompt=base_prompt,
        base_prompt_source=base_prompt_source,
        bible_source=bible_source, bible_md=bible_md,
        body_map=body_map, body_map_parts=body_map_parts,
        development_md=development_md,
        semi_stable_text=semi_stable_text,
        dynamic_text="\n\n".join(dynamic_parts),
        semi_stable_sections=capture_sections(semi_stable_parts, prefix="stable"),
        dynamic_head_sections=capture_sections(head_parts, prefix="head"),
        dynamic_sections=capture_sections(dynamic_parts, prefix="dynamic"),
        section_root=_section_root_for(env, ctx, task), section_task_id=str(task.get("id") or ""),
        user_content_json=json.dumps(_first_user_content(task, env, attachment_facts=attachment_facts),
                                     ensure_ascii=False, sort_keys=True),
        initial_attachment_facts=attachment_facts,
        development_required=required,
        reference_books=books,
        reference_book_errors=book_gaps,
        delegated_focus=is_child,
        dynamic_head_text="\n\n".join(head_parts),
        memory_view=view if budget_capture is None else None, memory_view_sequence=view.chronicle_sequence,
        supplementary_messages_json=json.dumps(supplementary_messages, ensure_ascii=False, sort_keys=True),
        opening_program_address=admission_note(task).get("row_address", ""),
        connections=connections,
        held_note_resume=held_resume,
    )


def _capture_presence_section(env: Any, task: Dict[str, Any], task_metadata: Dict[str, Any],
                              canonical_root: pathlib.Path) -> str:
    """Render Presence for this task's actual reply carrier and audience."""
    try:
        from ouroboros.consciousness_authority import is_focus_wake
        from ouroboros.place_reply import place_state_now, records_only, reply_carrier, speak_line
        from ouroboros.presence_context import build_presence_context_section

        inline = bool(task.get("_presence_turn")) or is_focus_wake(task_metadata)
        scheduled = bool(task_metadata.get("schedule_occurrence")) and not task.get("_presence_turn")
        # The same carrier that speaks this root's final names its audience; where its connector declares a door
        # the finish is a record and the doors are named instead (FOCUS does both inline).
        spoken = not inline and not scheduled and bool(reply_carrier(task_metadata))
        records = spoken and records_only(task_metadata)
        return build_presence_context_section(
            pathlib.Path(env.drive_root),
            task_metadata.get("presence"),
            str(task.get("id") or ""),
            status_root=canonical_root,  # a forked promoted root finds its binding's work canonically
            scheduled=scheduled,
            answers_conversation=spoken and not records,
            record_line=speak_line(task_metadata, state=place_state_now(canonical_root, task_metadata)) if records else "",
            inline=inline,
        )
    except Exception:
        log.debug("Failed to inject presence context", exc_info=True)
        return ""


def _deep_review_pointer(path: pathlib.Path, reader: Callable[[], str]) -> str:
    """The last deep self-review as a source pointer, from the report's own bytes only.

    Its provenance header names ``generated_at`` and ``source_revision``; a report
    without one is undated, never dated by its file time or today's clock, so the
    cached block changes only when the report does. ``reader`` names how this actor opens it.
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return ""
    except OSError as exc:
        return f"## Last Deep Self-Review\n\nReport source unavailable ({type(exc).__name__}): {reader()}."
    text = raw.decode("utf-8", errors="replace")
    if not text.strip():
        return ""
    first = text.split("\n", 1)[0]
    facts = {key: "unknown" for key in ("generated_at", "source_revision")}
    if first.startswith("<!-- deep-review provenance:"):
        for key in facts:
            match = re.search(rf"(?:^|[ ,]){key}=([^ ,]+)", first)
            facts[key] = match.group(1) if match else "unknown"
        provenance = f"generated_at={facts['generated_at']}, source_revision={facts['source_revision']} (its provenance header)"
    else:
        provenance = "generated_at=unknown, source_revision=unknown (no provenance header)"
    return ("## Last Deep Self-Review\n\n"
            f"A historical report kept at its source, not in this context: {provenance}, {len(text)} chars. "
            "It is not a verdict on the current tree; recheck any finding against current evidence. "
            f"Read: {reader()}.")


@timed_section("memory_view")
def _capture_memory_view(task: Dict[str, Any], canonical_root: pathlib.Path, ctx: Any, *,
                         declared: bool = False, rendered: Optional[list] = None,
                         budget_capture: Optional[dict] = None) -> Tuple[Any, Any]:
    """``(ViewSpec, the captured view)``, captured once from the canonical root (``memory_view_job.held_view``): the
    capture as its canonical JSON gives it back, the one instance every reader of this plan reads; a budget read's
    own passive capture as it is, read in this process (the meter holds it, the core none).

    A declared request's spec is the role's with its omissions (``_declared_omissions``). ``rendered`` receives the
    rows of my human's words the view printed (``capture_memory_view``)."""
    from ouroboros.memory_view_job import held_view

    spec = _view_spec(task, canonical_root, ctx)
    if declared:
        spec = _declared_omissions(task, spec)
    if budget_capture is not None:
        from dataclasses import replace
        from ouroboros.memory_view import capture_memory_view

        # Open conversations and the current assignment are work, not standing memory. No legacy import or owner-row
        # staging for this read; keep the Main room identity so labelled late reviews and claimed heads still match.
        spec = replace(spec, room_page=False, room_lanes=False, origin_words=False, other_conversations=False, owner_words=False)
        snapshot = capture_memory_view(canonical_root, task, spec, activate=False)
        budget_capture["memory_view"] = snapshot
        return spec, snapshot  # the meter holds this object; the core holds none (below)
    return spec, held_view(canonical_root, task, spec, rendered=rendered)


def _view_spec(task: Dict[str, Any], canonical_root: pathlib.Path, ctx: Any) -> Any:
    """The role's ``ViewSpec`` for this start, read with the focus's metadata where it has any."""
    from ouroboros.memory_view import view_spec_for_task

    return view_spec_for_task(task, canonical_root, ctx=ctx if isinstance(getattr(ctx, "task_metadata", None), dict) else None)


def _start_frame_texts(env: Any, memory: Memory, ctx: Any, spec: Any, connections: Tuple[str, str]) -> List[Tuple[str, str]]:
    """The named texts an undeclared, non-child start's every request holds whole (the start bound's reads).

    Each is read by its own producer, as the capture reads it: SYSTEM and BIBLE; the tier-0 sections (identity, the
    scratchpad and, where the view holds knowledge, the overview); the ordinary marks this view keeps, from an active
    chronicle only, without the room names a capture reads; the connections form of fewer escaped characters.
    """
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_view import json_chars
    from ouroboros.context_layout import TIER0_ALWAYS_FULL
    from ouroboros.context_sections import _shared_understanding
    from ouroboros.knowledge import OVERVIEW_TOPIC, resolve_knowledge_address

    root = memory.drive_root
    texts = [("system prompt", _read_governance_source(env, _BASE_PROMPT_PATH)[0]),
             ("constitution", "## BIBLE.md\n\n" + _read_governance_source(env, "BIBLE.md")[0])]
    sections = [*build_memory_sections(memory, partition="stable", ctx=ctx, runtime_reader=True),  # as sent
                *build_memory_sections(memory, partition="volatile", ctx=ctx)]
    if spec.knowledge:
        sections.append(_shared_understanding(resolve_knowledge_address(root, OVERVIEW_TOPIC, "global"))[0])
    names = {"shared_understanding": "overview"}
    texts += [(names.get(part.section_id, part.section_id), part.full_text) for part in sections
              if isinstance(part, HostSection) and part.section_id in TIER0_ALWAYS_FULL]
    store = ChronicleStore(root)
    if (store.activation() or {}).get("kind") == "activation":
        from ouroboros.memory_view import _capture_marks, _marks_text

        ordinary = [mark for mark in _capture_marks(store, spec, lambda *_a, **_kw: "") if not mark.get("late_review")]
        if ordinary:
            texts.append(("marks", _marks_text(ordinary)))
    return [*texts, ("connections", min(connections, key=json_chars))]


def _context_fit_route(
    task: Dict[str, Any],
    *,
    allow_fetch: bool,
) -> Tuple[Dict[str, Any], Any]:
    """Compatibility seam for callers/tests that patch exact-route resolution."""
    return resolve_context_fit_route(task, allow_fetch=allow_fetch)


def build_context_fit_plan(
    env: Any,
    memory: Memory,
    task: Dict[str, Any],
    review_context_builder: Optional[Any] = None,
    *,
    preferred_mode: Optional[str] = None,
    ctx: Any = None,
    tool_schemas: Optional[List[Dict[str, Any]]] = None,
    route_resolver: Optional[Any] = None,
    tool_registry: Any = None,
    reasoning_effort: str = "",
    nano_base: Optional[Tuple[str, ...]] = None,
) -> ContextFitPlan:
    """Compatibility wrapper over the cohesive context-fit implementation; a start whose always-whole core cannot fit
    its known window is refused before the capture (``context_start_bound``)."""
    from ouroboros import context_start_bound

    # The first bound and full fit both precede the loop's handler installation.
    # This text actor will bind enable_tools to the selected resident list at loop entry.
    if nano_base is None and ctx is not None and getattr(tool_registry, "_ctx", None) is ctx:
        from ouroboros.tools.tool_discovery import mark_text_schemas

        ctx._schema_reference_registry = tool_registry
        tool_schemas = mark_text_schemas(tool_registry, tool_schemas)
    preferred = str(preferred_mode or get_context_mode() or "max")
    connections = _connections(tool_registry, task, nano_base is not None)
    canonical_root, context_memory = _canonical_memory(env, memory, task)
    timed("start_bound", context_start_bound.refuse_before_capture, task, ctx,
          spec=lambda: _view_spec(task, canonical_root, ctx),
          frame_texts=lambda spec: _start_frame_texts(env, context_memory, ctx, spec, connections),
          route_resolver=route_resolver or _context_fit_route, tool_schemas=tool_schemas, nano_base=nano_base,
          reasoning_effort=reasoning_effort, preferred=preferred)
    core = _capture_context_core(env, memory, task, review_context_builder, ctx, tool_registry, connections=connections)
    return _build_context_fit_plan(
        env,
        core,
        task,
        preferred_mode=preferred,
        route_resolver=route_resolver or _context_fit_route,
        tool_schemas=tool_schemas,
        reasoning_effort=reasoning_effort,
        nano_base=nano_base,
        tool_registry=tool_registry if ctx is not None and getattr(tool_registry, "_ctx", None) is ctx else None,
    )


def _record_memory_view(env: Any, memory: Memory, task: Dict[str, Any], ctx: Any,
                        plan: ContextFitPlan) -> Dict[str, Any]:
    """The view fact of the first send's projection: on the task context and one event receipt."""
    facts = dict(plan.projection(plan.initial_mode).memory_facts or {})
    if not facts:  # a projection without a view fact records nothing
        return {}
    if ctx is not None:
        from ouroboros.memory_floor import trace_facts

        ctx.memory_view_facts = trace_facts(facts)
    from ouroboros.transcript_prefix import _running_code
    from ouroboros.utils import append_jsonl

    root = pathlib.Path(task.get("budget_drive_root") or getattr(env, "budget_drive_root", None) or memory.drive_root)
    from ouroboros.capability_evidence import _age_seconds

    kind, observed = getattr(plan, "window_evidence", ("", ""))  # live, recorded, pool or unknown, and how old
    age = _age_seconds(observed) if observed else None
    evidence = {"window_evidence": {"kind": kind, "age_s": round(age) if age is not None and age != float("inf") else None}}
    view = getattr(getattr(plan, "core", None), "memory_view", None)
    job = vars(view).get("_job") if view is not None else None  # its job's measures, or why it was captured here
    if not append_jsonl(root / "logs/events.jsonl", {"ts": utc_now_iso(), "type": "context_memory_view", "code": _running_code(),
                                                     "task_id": str(task.get("id") or ""), **facts,
                                                     **({"tool_frame": frame} if (frame := getattr(plan, "tool_frame", "")) else {}),
                                                     **(evidence if kind else {}), **section_spans(),
                                                     **({"view_job": job} if job else {})}):
        log.warning("Context memory view receipt could not be written")
    return facts


def build_llm_messages(
    env: Any,
    memory: Memory,
    task: Dict[str, Any],
    review_context_builder: Optional[Any] = None,
    ctx: Any = None,
    *, tool_schemas: Optional[List[Dict[str, Any]]] = None, route_resolver: Optional[Any] = None,
    tool_registry: Any = None, reasoning_effort: str = "", nano_base: Optional[Tuple[str, ...]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The first request of a task: the plan's projection for its starting mode, and the cap info.

    No model is called on this path: my memory is rendered, never prepared by a paid pass;
    a window too small for it addresses lines and pages instead. ``reasoning_effort`` is the first send's,
    which shapes the request on a direct OpenAI reasoning route (``context_measurement._request_shapes``).
    """
    # Keep the legacy public shape while publishing the immutable plan on the
    # existing ToolContext for the ordinary loop.  Commit/scope reviewers do not
    # call this builder and therefore cannot take the Low retry.
    plan = build_context_fit_plan(
        env,
        memory,
        task,
        review_context_builder,
        preferred_mode=get_context_mode(),
        ctx=ctx,
        tool_schemas=tool_schemas,
        route_resolver=route_resolver,
        tool_registry=tool_registry,
        reasoning_effort=reasoning_effort,
        nano_base=nano_base,
    )
    if ctx is not None:
        from ouroboros.dialogue_provenance import admission_note

        ctx._admission_author = admission_note(task)
        ctx.context_fit_plan = plan
    messages = plan.messages_for(plan.initial_mode)
    if captured := getattr(plan.core, "initial_attachment_facts", None):
        from ouroboros.attachment_access import note_files
        from ouroboros.context_assembly_trace import note_contribution

        note_contribution(ctx, messages[1], "attachment_manifest", form="opening_input", observation=captured)
        note_files(ctx, captured, "opening")
    cap_info: Dict[str, Any] = {"context_fit": {
        "core_sha256": plan.core_sha256,
        "preferred_mode": plan.preferred_mode,
        "initial_mode": plan.initial_mode,
        "route_fp": plan.route_fp,
        "evidence_status": plan.status,
        "evidence_stale": plan.stale,
        "window_tokens": plan.window_tokens,
        "max_estimated_tokens": plan.max_projection.estimated_tokens,
        "max_calibrated_tokens": plan.max_projection.calibrated_tokens,
        "low_estimated_tokens": plan.low_projection.estimated_tokens,
        "low_calibrated_tokens": plan.low_projection.calibrated_tokens,
        "nano_estimated_tokens": plan.nano_projection.estimated_tokens if plan.nano_projection else None,
        "nano_calibrated_tokens": plan.nano_projection.calibrated_tokens if plan.nano_projection else None,
    }}
    view_facts = _record_memory_view(env, memory, task, ctx, plan)
    if view_facts:
        cap_info["memory_view"] = view_facts
    if (checkpoint := wake_start_checkpoint(task, plan)) is not None:  # the round boundary's record, made at the start
        from ouroboros.loop_messages import _emit_checkpoint_event
        _emit_checkpoint_event(getattr(ctx, "event_queue", None), str(task.get("id") or ""),
                               pathlib.Path(env.drive_root) / "logs", checkpoint)
    from ouroboros.held_notes import chosen_note_unheld

    # The task's own requirement, not its view, decides; so does the note its opener chose for this room.
    if refusal := required_book_unavailable(plan.core) or chosen_note_unheld(task, plan.core):
        cap_info["authority_source_unavailable"] = refusal
    return messages, cap_info
