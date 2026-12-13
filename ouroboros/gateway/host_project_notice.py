"""``POST /project-notice``: a skill holding the ``project_notice`` grant leaves one signed line in an open Project.

The ordinary grant for the skill's current files admits the request, checked after its body is read and just before
the write, with the token's review and enablement against the same content hash; no grant lock is held. The skill
names the Project; the host writes one ``project_notice`` System row signed ``Notice · <skill>`` in that Project's room
alone. The row's id comes from the skill, the Project and the skill's delivery key, so a retry returns the original
row and the same key with other text is refused. The live frame stays local; no task, model turn or mirror starts. An
address that is not an open Project is refused, never redirected to Main. A Project's line may name the room
identity it was addressed to (``expected_incarnation``, as a work's placement gives it): a room closed and reopened
since is another one and is refused, and an identity that cannot be proved now is asked again (503). Main is chosen
only explicitly (``project_id: null``) under the ``notify_owner`` grant: the same keyed row in this installation's
Main, never the owner's external primary chat (``/notify``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import pathlib
import re

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros import dialogue_store
from ouroboros.chat_references import projection_fields
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.gateway._helpers import run_sync_to_completion
from ouroboros.gateway.host_notify import NOTIFY_TEXT_MAX_CHARS
from ouroboros.gateway.host_service import HostServiceAuthError, _authenticated, _json_error
from ouroboros.host_notice import project_notice_display, project_notice_receipt
from ouroboros.project_closure import return_identity
from ouroboros.project_facts import sanitize_project_id
from ouroboros.project_registry_recovery import registry_path, writer_lock
from ouroboros.projects_registry import PROJECT_ACTIVE, get_reserved_project
from supervisor.message_ingress import _chat_record

log = logging.getLogger(__name__)
_DELIVERY_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


def _deliver(ctx, skill_name, token_payload, project_id, key, text, expected=None):
    from supervisor import message_bus

    root = ctx.data_dir
    bridge = message_bus.try_get_bridge()
    if bridge is None or message_bus.DATA_DIR is None or pathlib.Path(message_bus.DATA_DIR).resolve() != root.resolve():
        raise RuntimeError("the local chat writer is unavailable")
    # The one admission that decides, as late as /notify's: the request's token, its review and enablement, and the
    # grant, all for the skill's current files. Off, Repair or new bytes after this point do not retract the row.
    loaded = ctx._assert_active_token(skill_name, token_payload)
    ctx.require_permission(skill_name, token_payload, "notify_owner" if project_id is None else "project_notice",
                           loaded=loaded)
    identity = hashlib.sha256(json.dumps([skill_name, project_id, key]).encode()).hexdigest()
    # A Project close takes this writer lock: one ordered before the commit refuses the row, one after it waits.
    with writer_lock(registry_path(root)) if project_id is not None else contextlib.nullcontext():
        if project_id is None:
            chat_id = WEB_UI_CHAT_ID
        else:
            project = get_reserved_project(root, project_id, strict=True)
            if not project or project["lifecycle"] != PROJECT_ACTIVE or "closed" in project:
                raise HostServiceAuthError("no open Project has this ID")
            # Compared under the lock a close and a reopen take, so the room cannot change before the row is written.
            if expected is not None and (current := return_identity(project, project_id, PROJECT_ACTIVE)) != expected:
                if current is None:
                    raise RuntimeError("the Project's return identity is unproved")  # not confirmed: asked again
                raise HostServiceAuthError("this Project is not the room the notice was addressed to")
            chat_id = project["chat_id"]
        _, row = _chat_record(
            "system", chat_id, 0, project_notice_receipt(skill_name), drive_root=root, source=skill_name,
            client_message_id="project-notice:" + identity, record_type="project_notice",
            message_meta={"role": "system", "system_type": "project_notice", "narration": False},
        )
        row["agent_note_text"] = text
        receipt = dialogue_store.append(root, "chat", row, feed=True, room_revisions=True)
    saved = receipt.row
    if not receipt.duplicate:
        try:
            bridge.send_message(chat_id, project_notice_display(saved), ts=saved["ts"], role="system",
                                system_type="project_notice", local_only=True,
                                committed_project_chat_id=None if project_id is None else chat_id,
                                progress_meta={"source": skill_name, **projection_fields(saved)})
        except Exception:
            log.warning("Live frame for a committed Project notice could not be sent", exc_info=True)
    return {"ok": True, "chat_id": chat_id, "ts": saved["ts"], "notice_ref": f"{chat_id}:{saved['client_message_id']}"}


async def api_project_notice(request: Request) -> JSONResponse:
    ctx = request.app.state.host_service_context
    try:
        # Who is calling, for the rate limit; the grant is checked once, after the body, beside the write.
        skill_name, token_payload = await _authenticated(ctx, request.headers.get("x-skill-token", ""))
        if not ctx.rate_limiter.allow(f"{skill_name}:project_notice"):
            return _json_error("rate limit exceeded", 429)
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            return _json_error("invalid json", 400)
        if not isinstance(body, dict) or set(body) - {"expected_incarnation"} != {"project_id", "delivery_key", "text"}:
            return _json_error("expected project_id, delivery_key and text", 400)
        project_id, key, text = body["project_id"], body["delivery_key"], body["text"]
        expected = body.get("expected_incarnation")
        if "expected_incarnation" in body and (project_id is None or not isinstance(expected, str) or not expected):
            return _json_error("expected_incarnation is a Project's room identity: a non-empty string", 400)
        if ((project_id is not None and (not isinstance(project_id, str) or not project_id
                                         or project_id != sanitize_project_id(project_id)))
                or not isinstance(key, str) or not _DELIVERY_KEY.fullmatch(key)
                or not isinstance(text, str) or not text.strip() or len(text) > NOTIFY_TEXT_MAX_CHARS
                or text.splitlines() != [text]
                or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in text)):
            return _json_error("expected a canonical Project ID, delivery key and one short line of text", 400)
        # Queue on the ASGI loop before taking a worker. Keep the slot until an already started write settles.
        async with request.app.state.project_notice_writer:
            result = await run_sync_to_completion(_deliver, ctx, skill_name, token_payload, project_id, key, text,
                                                  expected)
    except HostServiceAuthError as exc:
        return _json_error(str(exc), 403)
    except dialogue_store.ProjectNoticeConflict:
        return _json_error("delivery key already used with different text", 409)
    except Exception:
        log.warning("Project notice write was not confirmed", exc_info=True)
        return JSONResponse({"ok": False, "status": "not_confirmed"}, status_code=503)
    return JSONResponse(result)
