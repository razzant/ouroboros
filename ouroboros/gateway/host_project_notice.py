"""Write a skill's notice to one explicitly granted Project."""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import re
from contextlib import contextmanager

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros import dialogue_store
from ouroboros.chat_references import projection_fields
from ouroboros.gateway.host_notify import NOTIFY_TEXT_MAX_CHARS
from ouroboros.gateway.host_service import HostServiceAuthError, _authenticated, _bounded_host_read, _json_error
from ouroboros.project_facts import sanitize_project_id
from ouroboros.project_registry_recovery import registry_path, writer_lock
from ouroboros.projects_registry import PROJECT_ACTIVE, get_reserved_project
from ouroboros.skill_grant_follow import project_notice_grant
from supervisor.message_ingress import _chat_record

log = logging.getLogger(__name__)
_DELIVERY_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_PROJECT_ACCESS_DENIED = "Project notice access is unavailable"


def _active_project(root, project_id):
    project = get_reserved_project(root, project_id, strict=True)
    if not project or project["lifecycle"] != PROJECT_ACTIVE or "closed" in project:
        raise HostServiceAuthError(_PROJECT_ACCESS_DENIED)
    return project


def _deliver(ctx, skill_name, token_payload, project_id, key, text):
    from supervisor import message_bus

    root = ctx.data_dir
    bridge = message_bus.try_get_bridge()
    if bridge is None or message_bus.DATA_DIR is None or pathlib.Path(message_bus.DATA_DIR).resolve() != root.resolve():
        raise RuntimeError("the local chat writer is unavailable")
    project = _active_project(root, project_id)
    chat_id = project["chat_id"]
    identity = hashlib.sha256(json.dumps([skill_name, project_id, key]).encode()).hexdigest()
    _, row = _chat_record(
        "system", chat_id, 0, f"Notice · {skill_name}\n{text}", drive_root=root, source=skill_name,
        client_message_id="project-notice:" + identity, record_type="project_notice",
        message_meta={"role": "system", "system_type": "project_notice", "narration": False},
    )

    @contextmanager
    def authorize():
        skill = ctx.recheck_token(skill_name, token_payload)
        fresh = _active_project(root, project_id)
        if any(fresh.get(field) != project.get(field) for field in ("chat_id", "routing_incarnation", "created_at")):
            raise HostServiceAuthError(_PROJECT_ACCESS_DENIED)
        with project_notice_grant(root, skill, fresh) as granted:
            if not granted:
                raise HostServiceAuthError(_PROJECT_ACCESS_DENIED)
            yield

    # Lifecycle edits use this same writer lock. Take it before the dialogue
    # lease, then hold the Project and grant witnesses through the row commit.
    with writer_lock(registry_path(root)):
        receipt = dialogue_store.append(root, "chat", row, feed=True, room_revisions=True, project_notice_guard=authorize)
    saved = receipt.row
    if not receipt.duplicate:
        try:
            bridge.send_message(chat_id, saved["text"], ts=saved["ts"], role="system", system_type="project_notice",
                                progress_meta={"source": skill_name, **projection_fields(saved)}, local_only=True)
        except Exception:
            log.warning("Live frame for a committed Project notice could not be sent", exc_info=True)
    return {"ok": True, "chat_id": chat_id, "ts": saved["ts"], "notice_ref": f"{chat_id}:{saved['client_message_id']}"}


async def api_project_notice(request: Request) -> JSONResponse:
    ctx = request.app.state.host_service_context
    token = request.headers.get("x-skill-token", "")
    try:
        skill_name, token_payload = await _authenticated(ctx, token)
        if not ctx.rate_limiter.allow(f"{skill_name}:project_notice"):
            return _json_error("rate limit exceeded", 429)
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            return _json_error("invalid json", 400)
        if not isinstance(body, dict) or set(body) != {"project_id", "delivery_key", "text"}:
            return _json_error("expected project_id, delivery_key and text", 400)
        project_id, key, text = body["project_id"], body["delivery_key"], body["text"]
        if (not isinstance(project_id, str) or not project_id or project_id != sanitize_project_id(project_id)
                or not isinstance(key, str) or not _DELIVERY_KEY.fullmatch(key)
                or not isinstance(text, str) or not text.strip() or len(text) > NOTIFY_TEXT_MAX_CHARS
                or text.splitlines() != [text] or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in text)):
            return _json_error("expected a canonical Project ID, delivery key and one short line of text", 400)
        result = await _bounded_host_read(ctx, lambda: _deliver(ctx, skill_name, token_payload, project_id, key, text))
    except HostServiceAuthError as exc:
        return _json_error(str(exc), 403)
    except dialogue_store.ProjectNoticeConflict:
        return _json_error("delivery key already used with different text", 409)
    except Exception:
        log.warning("Project notice write was not confirmed", exc_info=True)
        return JSONResponse({"ok": False, "status": "not_confirmed"}, status_code=503)
    return JSONResponse(result)
