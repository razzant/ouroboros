"""Task verbs that deliver material or questions to a human: photo/video/document,
link buttons and ``escalate`` (owner quiz at the root, parent mailbox below).
The link/quiz payload validators live with their emitting verbs, which own those
wire shapes; ``supervisor.message_bus`` re-validates through the same functions.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import pathlib
import uuid
from typing import Any, Dict, List, Optional

from ouroboros.delegate_reply import REPLY_TO_SCHEMA, validate_reply_target, reply_instruction
from ouroboros.tools.arg_feedback import argument_refusal
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from ouroboros.utils import path_for_prose


_MAX_PHOTO_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


def _refused(ctx: ToolContext, text: str) -> str:
    """A delivery refused for what the call named, before anything was sent: a corrected call repairs it."""
    return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=text))


def _delivery_path(ctx: ToolContext, file_path: str) -> tuple[Optional[pathlib.Path], str]:
    """The file a delivery verb names, or its published refusal. A relative path means the active workspace
    (read_file's default root), never the process cwd, and refuses without one; absolute and ``~`` stay as is."""
    fp = pathlib.Path(file_path).expanduser()
    if not fp.is_absolute():
        try:
            from ouroboros.tools.registry import active_repo_dir_for
            fp = pathlib.Path(active_repo_dir_for(ctx)).expanduser() / fp
        except Exception as e:
            return None, _refused(ctx, f"⚠️ Relative file path {file_path!r} has no active workspace to resolve against: {e}. Name the file by its absolute path.")
    return fp.resolve(), ""


def _file_not_found(ctx: ToolContext, file_path: str, fp: pathlib.Path) -> str:
    """A delivery miss; a relative request also names the workspace file it looked for."""
    where = "" if pathlib.Path(file_path).expanduser().is_absolute() else f" (resolved: {path_for_prose(str(fp))})"
    return _refused(ctx, f"⚠️ File not found: {path_for_prose(file_path)}{where}")


def _detect_image_mime(data: bytes) -> str:
    """Detect image MIME type from magic bytes."""
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return "image/png"
    if data[:2] == b'\xff\xd8':
        return "image/jpeg"
    if data[:4] == b'GIF8':
        return "image/gif"
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return "image/webp"
    return "application/octet-stream"


def _send_photo(ctx: ToolContext, file_path: str = "", image_base64: str = "",
                caption: str = "") -> str:
    """Send an owner-chat image from a file or legacy base64 payload."""
    _photo_chat_id = getattr(ctx, "current_chat_id", None)
    if _photo_chat_id is None or _photo_chat_id == "":  # 0 is a real hidden session
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text="⚠️ No active chat — cannot send photo."))

    actual_b64, mime, name = "", "image/png", "image"  # name: what the receipt's show line calls it

    if file_path:
        fp, refusal = _delivery_path(ctx, file_path)
        if fp is None:
            return refusal
        if not fp.exists():
            return _file_not_found(ctx, file_path, fp)
        if fp.stat().st_size > _MAX_PHOTO_FILE_BYTES:
            return _refused(ctx, f"⚠️ File too large ({fp.stat().st_size} bytes). Max: {_MAX_PHOTO_FILE_BYTES} bytes.")
        try:
            raw = fp.read_bytes()
            mime, name = _detect_image_mime(raw), fp.name
            actual_b64 = base64.b64encode(raw).decode()
        except Exception as e:
            return _publish_tool_result(ctx, ToolResult(status="error", code="LEGACY_TOOL_ERROR", text=f"⚠️ Failed to read image file: {e}"))
    elif image_base64:
        if image_base64 == "__last_screenshot__":
            if not ctx.browser_state.last_screenshot_b64:
                return _refused(ctx, "⚠️ No screenshot stored. Take one first with browse_page(output='screenshot').")
            actual_b64, name = ctx.browser_state.last_screenshot_b64, "last browser screenshot"
        else:
            actual_b64 = image_base64
    else:
        return _refused(ctx, "⚠️ Provide either file_path or image_base64.")

    if not actual_b64 or len(actual_b64) < 100:
        return _refused(ctx, "⚠️ Image data is empty or too short.")

    from ouroboros.tools.owner_delivery import (
        deliver_owner_event,
        own_words,
        publish_delivery_receipt,
        shown_material,
        stamp_lineage,
    )
    event = stamp_lineage(ctx, {
        "type": "send_photo",
        "chat_id": _photo_chat_id,
        "image_base64": actual_b64,
        "mime": mime,
        "caption": caption or "",
    }, said=own_words(ctx, "send_photo", "caption", caption))  # its own caption names its author; a label none
    shown = [shown_material(name, b64=actual_b64)]
    return publish_delivery_receipt(ctx, event, deliver_owner_event(ctx, event), "photo", shown)


_MAX_VIDEO_FILE_BYTES = 50 * 1024 * 1024  # 50 MB


def _detect_video_mime(file_path: str, data: bytes) -> str:
    """Detect video MIME type from path extension or magic bytes."""
    if len(data) >= 8 and data[4:8] == b'ftyp':
        return "video/mp4"
    if data[:4] == b'\x1a\x45\xdf\xa3':
        return "video/webm"
    mime, _ = mimetypes.guess_type(file_path)
    if mime and str(mime).lower().startswith("video/"):
        return mime
    return "video/mp4"


def _send_video(ctx: ToolContext, file_path: str = "", caption: str = "") -> str:
    """Send an owner-chat video from a file."""
    chat_id = getattr(ctx, "current_chat_id", None)
    if chat_id is None or chat_id == "":
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text="⚠️ No active chat — cannot send video."))
    if not file_path:
        return _refused(ctx, "⚠️ Provide a file_path.")

    fp, refusal = _delivery_path(ctx, file_path)
    if fp is None:
        return refusal
    if not fp.exists():
        return _file_not_found(ctx, file_path, fp)
    if fp.stat().st_size > _MAX_VIDEO_FILE_BYTES:
        return _refused(ctx, f"⚠️ File too large ({fp.stat().st_size} bytes). Max: {_MAX_VIDEO_FILE_BYTES} bytes.")

    try:
        raw = fp.read_bytes()
        mime = _detect_video_mime(str(fp), raw)
        actual_b64 = base64.b64encode(raw).decode()
    except Exception as e:
        return _publish_tool_result(ctx, ToolResult(status="error", code="LEGACY_TOOL_ERROR", text=f"⚠️ Failed to read video file: {e}"))

    from ouroboros.tools.owner_delivery import (
        deliver_owner_event,
        own_words,
        publish_delivery_receipt,
        shown_material,
        stamp_lineage,
    )
    event = stamp_lineage(ctx, {
        "type": "send_video",
        "chat_id": chat_id,
        "video_base64": actual_b64,
        "mime": mime,
        "caption": caption or "",
    }, said=own_words(ctx, "send_video", "caption", caption))  # its own caption names its author; a label none
    return publish_delivery_receipt(ctx, event, deliver_owner_event(ctx, event), "video", [shown_material(fp.name, raw)])


_MAX_DOCUMENT_FILE_BYTES = 50 * 1024 * 1024  # 50 MB (Telegram bot sendDocument limit)


def _detect_document_mime(file_path: str) -> str:
    """Best-effort MIME for an arbitrary document/file from its extension."""
    mime, _ = mimetypes.guess_type(file_path)
    return mime or "application/octet-stream"


def _send_file(ctx: ToolContext, file_path: str = "", caption: str = "") -> str:
    """Send an owner-chat document/file (report, archive, code, PDF, etc.) from a local path."""
    chat_id = getattr(ctx, "current_chat_id", None)
    if chat_id is None or chat_id == "":
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text="⚠️ No active chat — cannot send file."))
    if not file_path:
        return _refused(ctx, "⚠️ Provide a file_path.")

    fp, refusal = _delivery_path(ctx, file_path)
    if fp is None:
        return refusal
    if not fp.exists():
        from ouroboros.evidence_packs import materialize_path
        materialize_path(fp)  # a packed checkpoint handle is written back beside its name first
    if not fp.exists() or not fp.is_file():
        return _file_not_found(ctx, file_path, fp)
    mime = _detect_document_mime(str(fp))
    # Capture immutable, task-owned bytes before publishing a link. File delivery
    # stays available above the old inline limit without placing the file in RAM.
    try:
        from types import SimpleNamespace
        from urllib.parse import quote
        from ouroboros.artifacts import copy_file_to_task_artifacts, task_id_for_artifacts
        from ouroboros.gateway.files import download_url_for_local_file

        if getattr(ctx, "drive_root", None) is None:
            raise OSError("artifact context is unavailable")
        task_id = task_id_for_artifacts(ctx)
        record = copy_file_to_task_artifacts(ctx, fp, kind="user_file", immutable=True)
        if not record:
            raise ValueError("file was refused by the artifact store")
        metadata = getattr(ctx, "task_metadata", {}) or {}
        canonical = pathlib.Path(getattr(ctx, "budget_drive_root", None) or metadata.get("budget_drive_root") or ctx.drive_root)
        if canonical.resolve() != pathlib.Path(ctx.drive_root).resolve():
            record = copy_file_to_task_artifacts(SimpleNamespace(drive_root=canonical, task_id=task_id),
                                                 pathlib.Path(record["path"]), kind="user_file", immutable=True, expected=record)
        durable = pathlib.Path(record["path"])
        file_ref = {"kind": "task_artifact", "root": "artifact_store", "task_id": task_id,
                    "path": record["name"], "size": record["size"], "sha256": record["sha256"]}
        download_url = f"/api/tasks/{quote(task_id, safe='')}/artifacts/{quote(record['name'], safe='')}"
        compat_url = download_url_for_local_file(durable)
        # Existing transport subscribers can keep consuming bounded inline files.
        actual_b64 = base64.b64encode(durable.read_bytes()).decode() if record["size"] <= _MAX_DOCUMENT_FILE_BYTES else ""
    except (OSError, TypeError) as exc:
        # Preserve the historical bounded inline delivery when storage or an
        # older caller's artifact context is unavailable. No uncaptured URL or
        # reference is published, and source-read failures still refuse delivery.
        try:
            from ouroboros.store import open_for_read

            with open_for_read(fp) as source:
                raw = source.read(_MAX_DOCUMENT_FILE_BYTES + 1)
            if len(raw) > _MAX_DOCUMENT_FILE_BYTES:
                raise OSError(f"large file requires artifact capture: {exc}")
            actual_b64 = base64.b64encode(raw).decode()
            file_ref, download_url, compat_url = None, "", ""
        except OSError as read_error:
            return _publish_tool_result(ctx, ToolResult(status="error", code="LEGACY_TOOL_ERROR", text=f"⚠️ Failed to read or capture file: {read_error}"))
    except ValueError as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="LEGACY_TOOL_ERROR", text=f"⚠️ Failed to capture file: {exc}"))

    from ouroboros.tools.owner_delivery import (
        deliver_owner_event,
        own_words,
        publish_delivery_receipt,
        shown_material,
        stamp_lineage,
    )
    shown = [{"name": fp.name, "sha256": file_ref["sha256"], "size": file_ref["size"]} if file_ref
             else shown_material(fp.name, b64=actual_b64)]  # captured bytes, else the inline copy the frame carries
    event = stamp_lineage(ctx, {
        "type": "send_document",
        "chat_id": chat_id,
        "file_base64": actual_b64,
        "mime": mime,
        "filename": fp.name,
        "caption": caption or "",
        "download_url": download_url,
        "download_url_compat": compat_url,
        "file_ref": file_ref,
    }, said=own_words(ctx, "send_file", "caption", caption))  # its own caption names its author; a label none
    return publish_delivery_receipt(ctx, event, deliver_owner_event(ctx, event), f"file '{path_for_prose(fp.name)}'", shown)


from ouroboros.link_actions import (  # noqa: E402,F401 — the tool and the bus import them from here too
    _MAX_LINK_ACTIONS, LinkActionsValidationError, validate_link_actions,
)


_MAX_QUIZ_OPTIONS = 6
# A label is button text; it is refused beyond this bound, never sliced.
_MAX_QUIZ_LABEL_CHARS = 120


class QuizValidationError(ValueError):
    """Typed atomic refusal from the shared quiz payload validator."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _options_as_sent(options: Any) -> Any:
    """The options as the list they are: a list sent as its own JSON text has that one meaning, and nothing is no option."""
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except ValueError:
            pass
    return options or []


def validate_quiz_payload(
    question: Any, options: Any, stake: Any, assumption: Any,
    *, wait_for_answer: bool = False, max_wait_minutes: Any = None, task: Optional[dict] = None,
) -> Dict[str, Any]:
    """Return one cleaned quiz payload, or refuse the entire card.

    Shared by the asking tool and the message bus (one validator, two
    callers — the LinksOutbound pattern). Optional questions name an
    assumption; required waiting has no implied default answer.

    ``max_wait_minutes`` bounds a required wait only, and never past ``task``'s
    execution time limit (a wait counts as execution): beyond it that limit would
    end the task first, so a larger bound would be a promise the runtime cannot keep.

    The authored text (question, option details, stake, assumption) is kept
    whole: the card may be the only explanation its reader gets, so there is no
    quiz-specific length cap and nothing is silently cut (BIBLE P1). Only a
    label, which is button text, has a bound, and an over-long label refuses
    the card instead of being sliced.
    """
    problems: List[tuple[str, str]] = []  # all of them at once: each further refusal costs the asker a round
    q_text = str(question or "").strip()
    if not q_text:
        problems.append(("QUIZ_QUESTION_INVALID", "question is empty"))
    options = _options_as_sent(options)
    if not isinstance(options, list):
        problems.append(("QUIZ_OPTIONS_INVALID", f"options is {type(options).__name__}, not a list of "
                         "{label, detail, recommended}; leave it out for an open question"))
        options = []
    if len(options) > _MAX_QUIZ_OPTIONS:
        problems.append(("QUIZ_OPTIONS_INVALID", f"options has {len(options)} rows, a card holds at most {_MAX_QUIZ_OPTIONS}"))
    cleaned: List[Dict[str, Any]] = []
    for number, item in enumerate(options, 1):
        item = {"label": item} if isinstance(item, str) else item if isinstance(item, dict) else {}
        label = str(item.get("label") or "").strip()
        detail = str(item.get("detail") or item.get("description") or "").strip()  # the same words under another name
        if not label:
            problems.append(("QUIZ_OPTIONS_INVALID", f"option {number} has no label"))
        elif len(label) > _MAX_QUIZ_LABEL_CHARS:
            problems.append(("QUIZ_OPTIONS_INVALID", f"option {number}: its label has {len(label)} characters, a button "
                             f"holds at most {_MAX_QUIZ_LABEL_CHARS}; shorten it and put the rest into detail"))
        option: Dict[str, Any] = {"label": label}
        if detail:
            option["detail"] = detail
        if item.get("recommended") is True:  # the asker's recommendation rides with its option
            option["recommended"] = True
        cleaned.append(option)
    if sum(1 for option in cleaned if option.get("recommended")) > 1:
        # One recommendation: the durable record keeps one index, so every surface
        # (live card, replay, Telegram, parent frame) must be able to show the same one.
        problems.append(("QUIZ_RECOMMENDED_INVALID", "more than one option is marked recommended; mark at most one"))
    assumption_text = str(assumption or "").strip()
    if not isinstance(wait_for_answer, bool):
        problems.append(("QUIZ_WAIT_INVALID", "wait_for_answer must be true or false"))
    elif not assumption_text and not wait_for_answer:
        problems.append(("QUIZ_ASSUMPTION_REQUIRED", "assumption is empty: say there what you do until the answer comes, "
                         "for example your recommended option (only a root task can wait instead: wait_for_answer=true)"))
    bound = None
    try:
        bound = _validate_wait_bound(max_wait_minutes, wait_for_answer=wait_for_answer is True, task=task)
    except QuizValidationError as exc:
        problems.append((exc.code, str(exc)))
    if problems:
        raise QuizValidationError(problems[0][0], "; ".join(text.rstrip(".") for _, text in problems) + ".")
    return {
        "question": q_text,
        "options": cleaned,
        "stake": str(stake or "").strip(),
        "assumption": assumption_text,
        **({"max_wait_minutes": bound} if bound is not None else {}),
    }


# The escalate catalog entry lives beside its validator and handler: the
# description and field texts define the same wire shape validate_quiz_payload
# enforces (core.get_tools registers it).
ESCALATE_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "escalate",
    "description": (
        (
            'Escalate one decision outside my authority, or one my human asked me to ask, to the nearest mind '
            'that holds it: my human by card, a parent task by mailbox; within my authority I decide. A call takes '
            'question, options (0-6 rows of {label, detail, recommended}, none for an open question) and '
            'assumption, or wait_for_answer=true.\n\n'
            'Before asking: what did whoever set this work ask, in their words, and which condition, limit or '
            "doubt here is mine, a helper's or a reviewer's? What rests on a real fault, limit or boundary "
            "stays; the rest is mine to drop, and I act, naming the risk. Where my human's own words allow this "
            'kind of step, a detail they did not foresee is mine to settle: I do what I would have recommended, with the '
            'check I would have promised, or hand it to the work that can, and tell them in a line quoting them. I ask where '
            'they asked for a card and where those words end: a fact that breaks them, or a person, subject, sum, audience '
            'or irreversible loss they did not name.\n\n'
            'The card is read alone, later: explain the work, the fork, who raised it and its consequences in ordinary '
            'words, never bare IDs or names. Quote available words verbatim, name missing wording, label my '
            'interpretation. Offer real alternatives: my proposal and, at its strongest, any substantive position I or a '
            'helper set aside, with its cost and why; I mark my recommendation. By default I work on under my stated '
            'assumption; I wait only when the next step is irreversible, costly to redo or blocked. A clarification in my '
            'plain reply ends this turn; a waited question keeps it live. One card frames a shared cause for all affected '
            "works, named; another work's open card may already ask this. An applicable answer in view, a no included, needs "
            'no new card; my open cards follow it. Before finishing I close, with a reason, only my unanswered questions '
            'whose answer can no longer matter. From Presence work in a place conversation the card goes privately to Main: '
            'in a private chat with my human I tell them there, before any wait, what I asked and where; in a shared place '
            'I judge what suits that audience.'
        )
    ),
    "parameters": {"type": "object", "properties": {
        "reply_to": REPLY_TO_SCHEMA,
        "request_id": {"type": "string", "description": "For a card to my human: a key of my own, at most 128 characters. After an uncertain delivery I send the same fields under the same key, and no second card appears. Without a key every call makes a new card, except that an identical question from Presence work joins its first one."},
        "action": {"type": "string", "enum": ["ask", "close"], "default": "ask", "description": "ask sends a question; close retires one, with quiz_id and a reason. Closing records my decision, never my human's approval."},
        "quiz_id": {"type": "string", "description": "With action=close: the question to close."},
        "question_task_id": {"type": "string", "description": "With action=close: the task that asked, if not this one. I may close a question of my own, of the work this one continues or retries, or of a task that has finished; not another live task's."},
        "reason": {"type": "string", "description": "With action=close, required: why it is closed. My human reads it beside the question."},
        "materials": {"type": "array", "items": {"type": "object", "properties": {
            "task_id": {"type": "string", "description": "The task that has it: this one if omitted, a helper's, or that of the work this one continues or retries."},
            "name": {"type": "string", "description": "Its exact name in that task's result, never a path."},
        }, "required": ["name"], "additionalProperties": False}, "description": "Artifacts my human needs to answer, copied as they are now; no other is attached."},
        "question": {"type": "string", "description": "The decision, explained so that it can be read alone, in the reader's language. Markdown is rendered. Its length has no limit of its own."},
        "options": {"type": "array", "items": {"type": "object", "properties": {
            "label": {"type": "string", "description": "The choice in a few words, as its button shows it (at most 120 characters)."},
            "detail": {"type": "string", "description": "What this choice changes for my human: what they gain and what they give up, with any cost, delay or lost capability."},
            "recommended": {"type": "boolean", "description": "true on the one option I recommend."},
        }, "required": ["label"]}, "description": "Choices that exclude each other. My human can always answer in their own words instead, so no option is needed for that."},
        "stake": {"type": "string", "description": "What depends on this decision for my human or the work."},
        "assumption": {"type": "string", "description": "What I do until the answer comes. Required unless wait_for_answer=true. It is my assumption, not my human's answer."},
        "wait_for_answer": {"type": "boolean", "default": False, "description": "true, in a live root task only: after this batch of calls the work waits, without model calls. It stays alive with what it holds (its browser, task-session connections, services and, when it holds one, its folder's lane) until the answer, the wait bound, a restart or another ending. My waiting questions share one wait. The first incoming message ends it, even from another sender; only my human's answer answers the question. Waited for or not, the card stays answerable from Main after the task ends, and a late answer still arrives."},
        "max_wait_minutes": {"type": "integer", "description": "With wait_for_answer: the longest wait in whole minutes, within the task's own time limit; omitted, only that limit binds. When it runs out the work goes on with a notice. Silence is not an answer."},
    }},
}


def _validate_wait_bound(max_wait_minutes: Any, *, wait_for_answer: bool, task: Optional[dict] = None) -> Optional[int]:
    """The optional wait bound in whole minutes, capped by the task's execution time limit."""
    if max_wait_minutes is None or not wait_for_answer:
        # On an optional question a bound only spells out the documented default (no wait):
        # it takes the omitted path, and the asker's receipt says so.
        return None
    if (isinstance(max_wait_minutes, bool) or not isinstance(max_wait_minutes, int)
            or max_wait_minutes < 1):
        raise QuizValidationError(
            "QUIZ_WAIT_BOUND_INVALID",
            "max_wait_minutes must be a positive integer; omit it for an unbounded wait.",
        )
    from ouroboros.config import resolve_task_execution_timeout_sec

    # The bound the supervisor enforces: an explicit task budget narrows the global ceiling.
    ceiling_sec = resolve_task_execution_timeout_sec(task if isinstance(task, dict) else {})
    if ceiling_sec is None:  # no task lifetime: any positive bound is within it
        return int(max_wait_minutes)
    ceiling_minutes = int(ceiling_sec) // 60
    if ceiling_minutes == 0:
        raise QuizValidationError(
            "QUIZ_WAIT_BOUND_INVALID",
            "The task's execution time limit is shorter than one minute; "
            "omit max_wait_minutes (the execution limit still applies).",
        )
    if max_wait_minutes > ceiling_minutes:
        raise QuizValidationError(
            "QUIZ_WAIT_BOUND_INVALID",
            f"max_wait_minutes must be at most {ceiling_minutes} "
            "(the task's execution time limit); omit it for an unbounded wait.",
        )
    return int(max_wait_minutes)


def _known_sign_in_places(actions: list) -> None:
    """A sign-in place names a skill that declares that service: a typo would draw a button to no card, and the
    mind would hear it was delivered. The host's sign-in answers name the exact place."""
    from ouroboros.link_actions import sign_in_place
    from ouroboros.service_sign_in import declared_service

    for skill, service in filter(None, (sign_in_place(action.get("place")) for action in actions)):
        if declared_service(skill, service) is None:
            raise LinkActionsValidationError("SEND_LINKS_ARG_ERROR", f"skill {skill} declares no sign-in service "
                                             f"{service}; offer the place the host's sign-in answer names.")


def _known_mcp_servers(actions: list) -> None:
    """An MCP server's place names a server saved in Extensions → MCP servers, one switched off or with invalid
    settings included, as the saved settings hold it: nothing is configured, listed or contacted for this check."""
    from ouroboros.config import get_mcp_servers
    from ouroboros.link_actions import mcp_server_place
    from ouroboros.mcp_client import raw_server_id

    wanted = [server for server in (mcp_server_place(action.get("place")) for action in actions) if server]
    saved = {raw_server_id(entry) for entry in get_mcp_servers()} if wanted else set()
    for server in wanted:
        if server not in saved:
            raise LinkActionsValidationError("SEND_LINKS_ARG_ERROR", f"no MCP server {server} is saved in Extensions → "
                                             "MCP servers; use the id its tools' mcp_<server>__<tool> names carry.")


def _send_links(
    ctx: ToolContext,
    links: list | None = None,
    title: str = "",
) -> str:
    """Queue validated HTTP(S) links as first-class chat actions."""
    chat_id = getattr(ctx, "current_chat_id", None)
    if chat_id is None or chat_id == "":
        return "⚠️ SEND_LINKS_NO_CHAT: no active chat."
    try:
        actions = validate_link_actions(links)
        _known_sign_in_places(actions)
        _known_mcp_servers(actions)
    except LinkActionsValidationError as exc:
        # Validation rejects the whole batch before delivery. The adapter keeps
        # URL policy denials distinct from bad arguments, including TOO_MANY;
        # no links were sent on any of these branches.
        from ouroboros.tools.tool_result import LegacyTextResultAdapter

        return _publish_tool_result(ctx, LegacyTextResultAdapter.from_text(
            "send_links", f"⚠️ {exc.code}: {exc} No links were sent."))
    from ouroboros.tools.owner_delivery import deliver_owner_event, own_words, publish_delivery_receipt, stamp_lineage
    event = stamp_lineage(ctx, {
        "type": "send_links",
        "chat_id": chat_id,
        "title": str(title or "")[:240],
        "actions": actions,
    }, said=own_words(ctx, "send_links", "title", title))  # its own whole title names its author; a cut none
    return publish_delivery_receipt(ctx, event, deliver_owner_event(ctx, event), "link buttons")


def _quiz_host_facts(ctx: ToolContext, canonical_root: pathlib.Path, task_id: str, chat_id: int) -> str:
    """The host's one-sentence account under a root's owner card: which task asks,
    how its run started, and when the owner last wrote in this chat. Read from
    typed records only (the task record's ``run_origin`` provenance and the chat
    store), never from the question text; an unrecorded fact says unknown."""
    from ouroboros import dialogue_store as ds
    from ouroboros.consciousness_authority import CONSCIOUSNESS_INITIATOR
    from ouroboros.deadline_utils import parse_deadline_ts as moment, utc_now
    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.followup import FOLLOWUP_SOURCE

    def shown(when: Any) -> str:
        return when.strftime("%Y-%m-%d %H:%M UTC")

    meta = getattr(ctx, "task_metadata", {}) if isinstance(getattr(ctx, "task_metadata", {}), dict) else {}
    try:
        record = load_task_result(canonical_root, task_id) or {}
    except Exception:
        record = {}
    # The live metadata (which carries the owner door's stamp) laid over the
    # persisted record's own, as the post-task synthesis reads the same origin.
    metadata = {**(record.get("metadata") if isinstance(record.get("metadata"), dict) else {}), **meta}
    origin = run_origin({**record, "metadata": metadata})
    ref = metadata.get("origin_message_ref") or record.get("origin_message_ref")
    origin_task = str(origin.get("origin_task_id") or "")
    if origin.get("owner_ingress"):
        sent = moment(ref.get("ts")) if isinstance(ref, dict) else None
        started = "started by your message" + (f" of {shown(sent)}" if sent else "")
    elif origin.get("source") == FOLLOWUP_SOURCE and origin_task:
        started = f"started as a scheduled follow-up of task {origin_task}"
    elif origin.get("initiator") == CONSCIOUSNESS_INITIATOR:
        started = "started by background consciousness"
    elif origin.get("source") == "promote_chat_to_task":
        started = "started by promotion" + (f" from task {origin_task}" if origin_task else "")
    elif origin.get("schedule_id"):
        started = f"started by schedule {origin['schedule_id']}"
    elif origin_task:
        started = f"started from task {origin_task}"
    else:
        started = "origin unknown" + (f" (recorded source: {origin['source']})" if origin.get("source") else "")
    last = None
    coverage = ""
    try:
        before = None
        while (entry := ds.last_inbound(canonical_root, chat_id, before=before)) is not None:
            last = moment(entry.row.get("ts"))
            if last is not None:
                break
            before = entry.seq
        lower = entry.seq if entry else 0
        ds.require_imported(canonical_root, "chat", lower=lower)
        if ds.range_coverage(canonical_root, "chat", lower=lower)["gaps"]:  # a later message may be unreadable
            raise ds.StoreError("Dialogue history has recorded invalid intervals")
    except ds.StoreMigrating:
        last, coverage = None, " (history is still importing)"
    except ds.StoreError as exc:
        last, coverage = None, f" ({exc})"
    except Exception:
        last = None
    if last is None:
        seen = "your last message in this chat: unknown" + coverage
    else:
        minutes = max(0, int((utc_now() - last).total_seconds() // 60))
        seen = f"your last message in this chat: {shown(last)} ({minutes} minutes before this question)"
    return f"Asked by task {task_id}, {started}; {seen}."


def _questions_unavailable(ctx: ToolContext, what: str) -> str:
    """The ask's one storage refusal (``owner_quiz.record_asked``'s ``owner_questions_unavailable``, or its record
    unread before any repair): nothing accepted, sent or waited for; a retry asks again."""
    return argument_refusal(ctx, "QUIZ_MEMBERSHIP_UNAVAILABLE", [f"{what}; retry when storage is available."],
                            effect="The question was not accepted or sent; no wait was selected.")


def _escalate(
    ctx: ToolContext,
    question: str = "",
    options: list | None = None,
    stake: str = "",
    assumption: str = "",
    wait_for_answer: bool = False,
    max_wait_minutes: int | None = None,
    action: str = "ask",
    quiz_id: str = "",
    reason: str = "",
    question_task_id: str = "",
    materials: list | None = None,
    reply_to: dict | None = None,
    request_id: str = "",
    *, _computer_offer: Any = None,
) -> str:
    """One escalation verb for the whole tree (owner decision 31 hierarchy).

    A ROOT task addresses the OWNER: a typed quiz card in the chat
    (optional clarification continues under ``assumption``; required waiting
    preserves the task at the next completed-tool boundary, optionally only
    for ``max_wait_minutes`` before it resumes with a system notice).
    A SUBAGENT addresses its PARENT: a typed mailbox frame the parent answers
    with ``forward_to_worker`` or raises higher by calling ``escalate``
    itself, forwarding the payload verbatim. The owner only ever sees what no
    ancestor was willing to answer. Expiry stays structural (no host deadline):
    the task-done seam expires the active wait but preserves the unanswered card; a late answer is
    still accepted and reaches the chat as an ordinary owner message (В17a=A).
    A consciousness wake-up is an ordinary root turn here: it asks its owner
    through the same card and may wait for the answer like any other root.
    """
    meta = getattr(ctx, "task_metadata", {}) if isinstance(getattr(ctx, "task_metadata", {}), dict) else {}
    if action == "close":
        return _close_owner_question(ctx, quiz_id, reason, question_task_id)
    if action not in ("", "ask"):
        return argument_refusal(ctx, "QUIZ_ACTION_INVALID", ["action must be ask or close."], effect="The quiz was not sent.")
    try:
        payload = validate_quiz_payload(question, options, stake, assumption,
                                        wait_for_answer=wait_for_answer,
                                        max_wait_minutes=max_wait_minutes, task=meta)
    except QuizValidationError as exc:
        # Typed, and it says what did NOT happen: a refusal that only restates the rule is retried unchanged.
        return argument_refusal(ctx, exc.code, [str(exc)], effect="The quiz was not sent.")
    notes = ((" max_wait_minutes ignored: it applies only to wait_for_answer=true."
              if max_wait_minutes is not None and not wait_for_answer else "")
             + (" options came as text; the list written in it was read." if isinstance(options, str) and payload["options"] else ""))
    task_id = str(getattr(ctx, "task_id", "") or "").strip()
    if not task_id:
        return "⚠️ ESCALATE_UNAVAILABLE: escalate requires an active task context."
    from ouroboros.presence_owner_contact import contact_origin, contact_identity
    # A child still escalates to its parent, never directly to Main.
    parent_task_id = str(meta.get("parent_task_id") or "").strip()
    try:
        origin = contact_origin(ctx, allow_unattributed=True) if not parent_task_id else None
    except (OSError, ValueError) as exc:
        return argument_refusal(ctx, "OWNER_CONTACT_UNAVAILABLE", [str(exc)], effect="The quiz was not sent.")
    if origin is None and bool(getattr(ctx, "is_direct_chat", False)) and (
            not callable(getattr(ctx, "owner_wait_callback", None))):
        # Native conversations with a live continuation owner are addressable
        # through the same decision ingress.
        return ("⚠️ ESCALATE_UNAVAILABLE: this is a live owner conversation — "
                "ask the question directly in your reply instead of a card.")
    delegation_role = str(meta.get("delegation_role") or "").strip()
    wait_owner = callable(getattr(ctx, "owner_wait_callback", None)) or (
        origin is not None and callable(getattr(ctx, "review_wait_callback", None)))
    if wait_for_answer and (parent_task_id or not wait_owner):
        return ("⚠️ ESCALATE_UNAVAILABLE: the quiz was not sent: only a live root task can wait for its answer"
                + (", and this is a helper, whose question goes to its parent" if parent_task_id else "")
                + ". Send it without wait_for_answer and say in assumption what you do meanwhile.")
    if wait_for_answer:
        from ouroboros.contracts.chat_id_policy import is_a2a_chat_id

        if is_a2a_chat_id(getattr(ctx, "current_chat_id", None)):
            return "⚠️ ESCALATE_UNAVAILABLE: this machine-to-machine chat has no owner question delivery."
        from ouroboros.native_task_wait import armed_conflict

        if conflict := armed_conflict(ctx):  # checked before any card is recorded or sent
            return (f"⚠️ ESCALATE_UNAVAILABLE: {conflict}. The quiz was not sent; ask with "
                    "wait_for_answer=false now, or wait for the answer in a later turn.")
    if delegation_role not in ("", "root") and not parent_task_id:
        # A root has no parent. A child missing its lineage must not fall
        # through to the owner card path.
        return ("⚠️ ESCALATE_UNAVAILABLE: delegated context without a parent "
                "task id — record the open question in your result instead.")

    canonical_root = pathlib.Path(str(meta.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
    try:
        reply_to = validate_reply_target(ctx, reply_to)
        material_refs = _question_materials(ctx, canonical_root, task_id, materials)
    except (ValueError, OSError) as exc:
        return argument_refusal(ctx, "QUIZ_MATERIAL_INVALID", [str(exc)], effect="The quiz was not sent.")

    if parent_task_id:
        # Upward hop: descendant -> nearest LIVE ancestor (the mirror of
        # forward_to_worker). A live subagent may legitimately OUTLIVE its
        # direct parent (the queue keeps descendants running past a settled
        # intermediate), so one settled/unknown/cancel-pending link is not a
        # dead end — the walk continues toward the root; only a chain with NO
        # live ancestor is the typed terminal (decision 31: the owner-facing
        # card still belongs to the ROOT alone, so an orphaned subtree keeps
        # the assumption path).
        from ouroboros.install_identity import StoreForeign
        from ouroboros.owner_mailbox import write_task_message
        from ouroboros.task_status import FINAL_STATUSES, load_effective_task_result

        status_drive_root = pathlib.Path(str(meta.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
        from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED

        root_task_id = str(meta.get("root_task_id") or "").strip()
        target_id, data = "", {}
        candidate, seen = parent_task_id, set()
        for _ in range(10):
            if not candidate or candidate in seen or candidate == task_id:
                break
            seen.add(candidate)
            row = load_effective_task_result(status_drive_root, candidate)
            status = str(row.get("status") or "").lower()
            # A scheduled ancestor is a legitimate addressee (its mailbox is
            # drained when it starts); unknown/empty status is not.
            alive = bool(row) and status not in FINAL_STATUSES \
                and status in {STATUS_RUNNING, STATUS_SCHEDULED}
            if alive:
                try:
                    from ouroboros.cancel_intents import cancel_pending

                    if cancel_pending(status_drive_root, candidate):
                        alive = False
                except Exception:
                    pass
            if alive:
                target_id, data = candidate, row
                break
            next_candidate = str(row.get("parent_task_id") or "").strip()
            if not next_candidate and candidate != root_task_id:
                next_candidate = root_task_id
            candidate = next_candidate
        if not target_id:
            return ("⚠️ ESCALATE_PARENT_SETTLED: no live ancestor is left to "
                    f"answer (walked up from parent {parent_task_id}) — proceed "
                    "under your stated assumption and record the open question "
                    "in your result.")
        parent_task_id = target_id
        lines = [f"ESCALATION (decision requested): {payload['question']}"]
        lines.append("Options:" if payload["options"] else "Open question — answer in your own words.")
        lines += [
            f"{i + 1}. {row['label']}" + (f" — {row['detail']}" if row.get("detail") else "")
            + (" [recommended]" if row.get("recommended") else "")
            for i, row in enumerate(payload["options"])
        ]
        if payload["stake"]:
            lines.append(f"At stake: {payload['stake']}")
        for material in material_refs:
            lines.append(f"Decision material: task_id={material['task_id']}, name={material['name']} ({material['label']})")
        lines.append(f"I continue meanwhile under the assumption: {payload['assumption']}")
        reply_task = reply_to["starter_task_id"] if reply_to else task_id
        lines.append(
            f"Answer with forward_to_worker(task_id={reply_task}, message=..., reply_to=<address if supplied>), or "
            "escalate this question yourself (verbatim) if it is above your authority."
        )
        parent_drive = str(data.get("child_drive_root") or data.get("headless_child_drive_root") or data.get("drive_root") or "").strip()
        try:
            written = write_task_message(
                pathlib.Path(parent_drive) if parent_drive else status_drive_root,
                "\n".join(lines),
                task_id=parent_task_id,
                source_task_id=task_id,
                provenance="descendant_task",
                **({"reply_to": reply_to} if reply_to else {}),
            )
        except StoreForeign as exc:
            return _publish_tool_result(ctx, ToolResult(
                status="blocked", code="ACCESS_BLOCKED",
                text=f"⚠️ ESCALATE_UNWRITTEN: {exc.reason}: {exc}",
                meta={"reason": exc.reason, "path": str(exc.path)},
            ))
        if not written:
            return (f"⚠️ ESCALATE_UNWRITTEN: the mailbox write for parent {parent_task_id} was not confirmed; "
                    "a new send may duplicate it. Check with the parent before resending; request_id only deduplicates cards.")
        return (f"OK: escalated to parent task {parent_task_id}; continuing under "
                f"assumption: {payload['assumption']}"
                + ("\n" + reply_instruction(reply_to) if reply_to else "")
                + (f" ({notes.strip().rstrip('.')})" if notes else ""))

    # Root task: the owner gets a typed quiz card.
    from ouroboros.owner_quiz import _QUIZ_CAP, asked_or_full, record_asked

    fingerprint = ""
    if origin is not None or request_id:
        try:
            quiz_id, fingerprint = contact_identity(task_id, "quiz", {
                **payload, "wait_for_answer": wait_for_answer, "materials": material_refs,
                **({"reply_to": reply_to} if reply_to else {}),
            }, request_id)
        except ValueError as exc:
            return argument_refusal(ctx, "QUIZ_REQUEST_INVALID", [str(exc)], effect="The quiz was not sent.")
    else:
        quiz_id = uuid.uuid4().hex
    # The card's own chat, stored with the block: a late answer arriving after
    # this task is gone is delivered there, exactly where the card was shown.
    try:
        card_chat_id = int(getattr(ctx, "current_chat_id", None) or 0)
    except (TypeError, ValueError):
        card_chat_id = 0
    if origin is not None:
        from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
        card_chat_id = WEB_UI_CHAT_ID
    host_facts = _quiz_host_facts(ctx, canonical_root, task_id, card_chat_id)
    from ouroboros.mermaid_repair import authoring_step, delivered_fields, unshown  # identity keeps the author's words
    from ouroboros.store import StoreError
    repairable = unshown([payload.get("question"), payload.get("stake")],  # asked before or no room: never repaired
                         lambda: asked_or_full(canonical_root, task_id, quiz_id), unreadable=StoreError)
    if repairable is None:  # unread is not unasked: the ask's own refusal, before any repair or registration
        return _questions_unavailable(ctx, "Whether this question was already asked could not be read")
    if repairable:
        step = f"quiz:{quiz_id}" if fingerprint else authoring_step(ctx, emission=True)
        try:
            payload = {**payload, **delivered_fields(ctx, {name: payload[name] for name in ("question", "stake")
                                                           if payload.get(name)}, step=step)}  # one request for both
        except Exception as met:  # met before the question: the materials it already kept stay the task's
            if getattr(met, "effect_not_started", False) and material_refs:
                met.effect_not_started = ("the materials it retained (" + ", ".join(
                    str(ref.get("name")) for ref in material_refs) + ") stay registered with this task")
            raise
    question_text = payload["question"]
    asked = record_asked(
        canonical_root, task_id,
        quiz_id=quiz_id, question=question_text,
        options=[row["label"] for row in payload["options"]],
        option_details=[row.get("detail", "") for row in payload["options"]],
        recommended_index=next((i for i, row in enumerate(payload["options"]) if row.get("recommended")), None),
        stake=payload["stake"], assumption=payload["assumption"],
        wait_for_answer=wait_for_answer, chat_id=card_chat_id,
        max_wait_minutes=payload.get("max_wait_minutes"),
        host_facts=host_facts,
        materials=material_refs,
        **({"reply_to": reply_to} if reply_to else {}),
        presence_contact=origin,
        request_fingerprint=fingerprint,
        **({"_computer_offer": _computer_offer} if _computer_offer is not None else {}),
    )
    if asked.get("refused"):
        if asked["refused"] in {"request_id_conflict", "wait_ended"}:
            problem = ("The previous wait ended; use a new request_id to wait again" if asked["refused"] == "wait_ended"
                       else "this request_id already names a question with other fields; a new question needs its own")
            return argument_refusal(ctx, "QUIZ_REQUEST_CONFLICT", [problem],
                                    effect="The original question is unchanged; no new question or wait was selected.")
        if asked["refused"] == "owner_questions_unavailable":
            return _questions_unavailable(ctx, "The current-question address could not be registered")
        return (f"⚠️ ESCALATE_UNAVAILABLE: the quiz was not sent: this task may keep {_QUIZ_CAP} unanswered questions and has "
                "them. Closing one that no longer matters (action=close) makes room. "
                + ("No wait was selected." if wait_for_answer else f"Meanwhile your assumption stands: {payload['assumption']}"))
    from ouroboros.tools.owner_delivery import deliver_owner_event, show_record

    if asked.get("state") != "open":
        return f"OK: quiz {quiz_id} already {asked.get('state')}; no new question or wait was selected."
    mode = deliver_owner_event(ctx, {
        "type": "send_quiz",
        "chat_id": card_chat_id,
        "quiz_id": quiz_id,
        "question": asked["question"],  # the stored words, as its card and every retry say them
        "options": payload["options"],
        "stake": asked["stake"],
        "assumption": payload["assumption"],
        "state": "open",
        "task_id": task_id,
        "host_facts": host_facts,
        **({"presence_contact": origin} if origin else {}),
        **({"materials": material_refs} if material_refs else {}),
        **({"reply_to": reply_to} if reply_to else {}),
        **({"wait_for_answer": True} if wait_for_answer else {}),
    })
    delivered = "accepted for delivery" if mode == "live" else "queued for delivery"
    show = show_record(ctx, mode, [{**item, "name": item["label"]} for item in material_refs])  # as a send of them
    show = f"\n{show}" if show else ""
    if wait_for_answer:
        bound = payload.get("max_wait_minutes")
        ctx._owner_wait_requested = quiz_id
        # One batch shares one wait: an earlier question's bound must not outlive it.
        ctx._owner_wait_deadline_at, ctx._owner_wait_max_minutes = "", 0
        if bound:
            # An ABSOLUTE stamp, not a countdown: the bound must survive a
            # planned restart instead of starting over on the warm resume.
            import datetime

            from ouroboros.deadline_utils import utc_now

            ctx._owner_wait_deadline_at = (
                utc_now() + datetime.timedelta(minutes=int(bound))).isoformat()
            ctx._owner_wait_max_minutes = int(bound)
        limit = (f"the task waits up to {int(bound)} minutes after this tool batch, then "
                 "continues with a notice" if bound else "the task waits after this tool batch")
        return (f"OK: quiz {quiz_id} {delivered}; {limit}, "
                "preserving its live browser and releasing active execution capacity. "
                "Any incoming mail or an owner hurry request ends the wait; only an owner answer "
                "answers the question. Other mail leaves the card open. Stop and task deadlines still apply." + notes + show)
    return (f"OK: quiz {quiz_id} {delivered}; continuing under assumption: "
            f"{payload['assumption']}. The answer (if any) arrives as an owner "
            "quiz answer in a later round; the card stays answerable after this "
            f"task ends — a later answer reaches this chat as an ordinary owner message.{notes}{show}")


_CLOSE_REFUSALS = {  # what each refusal of ``owner_quiz.record_closed`` says to the mind that asked for the closing
    "close_reason_required": "reason is empty; your human reads it beside the closed question",
    "quiz_not_found": "the task that question_task_id names (this one if omitted) has no question with this quiz_id",
    "quiz_closed": "it is already closed",
    "quiz_already_answered": "it is already answered",
    "question_not_owned": "another live task asked it, so only that task or your human can close it",
    "secret_save_in_progress": "a secret entered on its card is being saved now",
}


def _close_owner_question(ctx: ToolContext, quiz_id: str, reason: str, question_task_id: str) -> str:
    """Explicit model closure through the existing canonical quiz and delivery seam."""
    from ouroboros.owner_quiz import record_closed
    from ouroboros.tools.owner_delivery import deliver_owner_event

    task_id = str(getattr(ctx, "task_id", "") or "")
    meta = getattr(ctx, "task_metadata", {}) or {}
    if not task_id or meta.get("parent_task_id") or meta.get("delegation_role") not in (None, "", "root"):
        return argument_refusal(ctx, "QUIZ_CLOSE_UNAVAILABLE", ["Only an active root may close an owner question."], effect="The question remains unchanged.")
    root = pathlib.Path(str(meta.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
    source_task = str(question_task_id or task_id)
    outcome = record_closed(root, source_task, quiz_id=quiz_id, reason=reason, actor_task_id=task_id)
    if not outcome.get("ok"):
        error = str(outcome.get("error"))
        return argument_refusal(ctx, "QUIZ_CLOSE_REFUSED", [_CLOSE_REFUSALS.get(error, error)], effect="The question remains unchanged.")
    block = outcome["block"]
    if source_task == task_id and getattr(ctx, "_owner_wait_requested", "") == str(quiz_id):
        # A model may ask and explicitly close within the same tool batch;
        # its next boundary must not sleep on a question it just retired.
        ctx._owner_wait_requested = ""
        ctx._owner_wait_deadline_at, ctx._owner_wait_max_minutes = "", 0
    # Retries preserve the first explanation and still heal an unwritten close row.
    mode = deliver_owner_event(ctx, {
        "type": "send_quiz_state", "task_id": source_task, "quiz_id": str(quiz_id),
        "state": "closed", "closed_reason": block["closed_reason"],
        "chat_id": block.get("publication_chat_id", block.get("chat_id", 0)),
    })
    return f"OK: quiz {quiz_id} explicitly closed; explanation {('accepted' if mode == 'live' else 'queued')} for delivery. No owner answer or approval was recorded."


def _question_materials(ctx: ToolContext, root: pathlib.Path, task_id: str, materials: Any) -> list:
    """Retain explicitly named existing artifacts under this question author's custody. ``label`` is display text: a POSIX name byte shows as its unquoted ``path_for_prose`` escape (distinct, since a backslash name is refused above); valid names, quote-leading included, stay as they are. Identity: the retained name, size and sha256."""
    if materials in (None, []):
        return []
    from types import SimpleNamespace
    from urllib.parse import quote

    from ouroboros.artifacts import copy_file_to_task_artifacts, registered_task_artifact
    from ouroboros.owner_quiz import question_task_owned_by
    from ouroboros.task_custody import task_artifact_stores
    from ouroboros.task_results import load_task_result, validate_task_id

    if not isinstance(materials, list):
        raise ValueError("materials must be a list of existing {task_id, name} artifact references")
    selected = []
    for ref in materials:
        if not isinstance(ref, dict) or set(ref) - {"task_id", "name"}:
            raise ValueError("materials accepts only task_id and name, never an arbitrary path")
        source_id = validate_task_id(str(ref.get("task_id") or task_id))
        name = str(ref.get("name") or "")
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError("material name must be an exact registered artifact filename")
        row = load_task_result(root, source_id) or {}
        permitted = question_task_owned_by(root, source_id, task_id)
        seen, ancestor = set(), row
        while not permitted and ancestor:
            parent = str(ancestor.get("parent_task_id") or "")
            if not parent or parent in seen:
                break
            seen.add(parent)
            permitted = question_task_owned_by(root, parent, task_id)
            ancestor = load_task_result(root, parent) or {}
        if not permitted:
            raise ValueError("material task is outside your own, descendant or recorded Continue/retry task line")
        records = [item for item in row.get("artifacts", []) if isinstance(item, dict) and item.get("name") == name]
        for drive in dict.fromkeys([root, pathlib.Path(ctx.drive_root)] if source_id == task_id else [root]):
            registered = registered_task_artifact(drive, source_id, name)
            if registered:
                records.insert(0, registered)
        stores = task_artifact_stores(root, source_id)
        if source_id == task_id:
            stores += task_artifact_stores(pathlib.Path(ctx.drive_root), source_id)
        record = next((item for item in records if item.get("path")
                       and pathlib.Path(str(item["path"])).name == name and any(
            pathlib.Path(str(item["path"])).resolve().parent == store for store in stores)), None)
        if not record or record.get("status") not in (None, "", "ready") or record.get("errors"):
            raise ValueError(f"material {source_id}/{path_for_prose(name)} is not an available registered task artifact")
        retained = copy_file_to_task_artifacts(SimpleNamespace(drive_root=root, task_id=task_id),
                                              record["path"], immutable=True, expected={key: record[key] for key in ("size", "sha256", "immutable") if key in record})
        if not retained:
            raise ValueError(f"material {source_id}/{path_for_prose(name)} could not be retained")
        selected.append({"task_id": task_id, "name": retained["name"], "label": name.encode("utf-8", "backslashreplace").decode("utf-8"),
                         "size": retained["size"], "sha256": retained["sha256"],
                         "download_url": f"/api/tasks/{quote(task_id, safe='')}/artifacts/{quote(retained['name'], safe='')}"})
    return selected
