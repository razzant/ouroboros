"""Shared Starlette HTTP-API helpers for thin route modules."""
from __future__ import annotations

import asyncio
import logging
import math
import pathlib
import time
from datetime import datetime, timezone
from typing import Any

import anyio
from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.utils import iter_jsonl_objects, json_dumps_utf8


_TRUE_LITERALS = frozenset({"1", "true", "yes", "on"})
_FALSE_LITERALS = frozenset({"0", "false", "no", "off"})


from ouroboros.jsonl_tail import ARCHIVE_BACKFILL_MAX  # noqa: E402


async def run_sync_to_completion(function, /, *args, **kwargs):
    """Run blocking request work without abandoning its custody on cancellation.

    The caller's cancellation is re-raised only after the one worker settles.
    Admission rollback/publication and materialization therefore retain their
    existing synchronous ownership, even when the HTTP waiter disconnects.
    """
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await settle_to_completion(worker)
        raise


async def settle_to_completion(task: asyncio.Task) -> None:
    """Wait until an owned task is done, through the caller's cancellation.

    Its failure is logged, not raised; a cancelled task still raises.
    """
    # Starlette streams use level cancellation; shield that scope while
    # also tolerating repeated raw asyncio Task.cancel() calls.
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                pass
            except Exception:
                break
        try:
            task.result()
        except Exception:
            logging.getLogger(__name__).debug(
                "Request worker failed while cancellation settled", exc_info=True,
            )


def read_rotated_jsonl_entries(
    live: pathlib.Path,
    archive_dir: pathlib.Path,
    archive_prefix: str,
    want: int,
    counts_toward_quota,
    max_archives: int = ARCHIVE_BACKFILL_MAX,
    *,
    include_gaps: bool = False,
) -> list | tuple[list, set[str]]:
    """Bounded, rotation-aware read of one JSONL log (v6.90.x P2).

    The reader itself lives in ``ouroboros/jsonl_tail.py`` (one bounded
    filtered tail for the endpoints AND context assembly); this wrapper keeps
    the gateway call shape and its parser seam (see above).
    """
    from ouroboros.jsonl_tail import read_rotated_jsonl_entries as _read

    return _read(
        live, archive_dir, archive_prefix, want, counts_toward_quota, max_archives,
        include_gaps=include_gaps, iter_objects=iter_jsonl_objects,
    )


def request_drive_root(request: Request) -> pathlib.Path:
    """Drive root pinned on ``request.app.state`` or the configured default."""
    from ouroboros.config import DATA_DIR
    state = getattr(request.app, "state", None)
    drive_root = getattr(state, "drive_root", None) if state is not None else None
    return pathlib.Path(drive_root) if drive_root is not None else pathlib.Path(DATA_DIR)


async def take_panic(request: Any, words: str, ingress: str, client_surface: Any = None) -> bool | None:
    """A page's or a program's Panic: None where nobody here can stop, else whether the stop it started is saved.

    Its door comes here before everything else it may load for a request: this needs only what came with the server."""
    from ouroboros.server_control import loaded_bridge, panic_input_confirmed, request_panic

    root = request_drive_root(request)  # the folder this door's publication is saved in
    if not request_panic(loaded_bridge(), words, data_dir=root,
                         startup_owner_command=getattr(request.app.state, "startup_owner_command", None),
                         evidence={"ingress": ingress, "client_surface": client_surface, "peer": {"address": request.client}}):
        return None
    return await panic_input_confirmed(data_dir=root)


def request_profile_scope(request: Request) -> str:
    """The serving generation's data-profile scope, frozen when it applied (``ServedUI.serving_profile_scope``, #3294);
    ``""`` on an app that applied none. Read from memory: no disk I/O on the request."""
    served_ui = getattr(getattr(getattr(request, "app", None), "state", None), "served_ui", None)
    return served_ui.serving_profile_scope() if served_ui is not None else ""


def request_repo_dir(request: Request) -> pathlib.Path:
    """Repo dir pinned on ``request.app.state`` or the configured default."""
    from ouroboros.config import REPO_DIR
    state = getattr(request.app, "state", None)
    repo_dir = getattr(state, "repo_dir", None) if state is not None else None
    return pathlib.Path(repo_dir) if repo_dir is not None else pathlib.Path(REPO_DIR)


def coerce_bool(value: Any, default: bool = False) -> bool:
    """Best-effort bool coercion accepting common HTTP truthy/falsy literals."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_LITERALS:
            return True
        if lowered in _FALSE_LITERALS:
            return False
    return default


def coerce_int(value: Any, default: int = 0) -> int:
    """Best-effort int coercion. Returns ``default`` on parse failure."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def request_base(request: Request) -> str:
    """Where this browser reached the server (its Origin, the deployment prefix kept): a sign-in returns there."""
    origin = request.headers.get("origin") or f"{request.url.scheme}://{request.url.netloc}"
    return origin.rstrip("/") + str(request.scope.get("root_path") or "")


async def request_json_or(request: Request, default: Any) -> Any:
    """The JSON object the request carries, ``default`` for an empty body, else ``None``.

    The ``Content-Type`` label is not read (``curl -d`` labels JSON as a form). A present body that is
    not a JSON object (malformed or wrongly encoded text, whitespace, ``null``, an array or a scalar)
    is ``None``, never ``default``: a route that acts on an absent body refuses every non-dict in its
    own response shape, so a body it cannot read never becomes its default action."""
    try:
        value = await request.json()
    except (ValueError, RecursionError):
        return None if await request.body() else default
    return value if isinstance(value, dict) else None


class UTF8JSONResponse(JSONResponse):
    """A strict UTF-8 JSON response that keeps POSIX filename bytes as JSON escapes."""

    def render(self, content: Any) -> bytes:
        return json_dumps_utf8(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def json_error(message: str, status: int = 500, **extra: Any) -> JSONResponse:
    """``JSONResponse({"error": message, **extra}, status_code=status)``."""
    payload: dict[str, Any] = {"error": message}
    payload.update(extra)
    return UTF8JSONResponse(payload, status_code=status)


def boot_precondition(body: dict) -> JSONResponse | None:
    """A command's or an agent note's optional ``if_boot``: refused before anything is queued when it is not a
    non-empty string (400) or the server restarted since that boot (409 ``boot_changed``); None otherwise."""
    if "if_boot" not in body:
        return None
    from ouroboros.server_liveness import BOOT

    expected = body["if_boot"]
    if not isinstance(expected, str) or not expected:
        return json_error("if_boot must be a non-empty boot.since string", 400, accepted=False)
    if expected != BOOT.snapshot(jobs=False)["since"]:
        return json_error("Ouroboros restarted before this command arrived.", 409, accepted=False, reason_code="boot_changed")
    return None


def unopened_error(app_state: Any, setup: str) -> JSONResponse:
    """The 409 of a door that found no open dialogue: a held start's own reason, else what ``setup`` still asks for."""
    from ouroboros.server_liveness import held_reason

    return json_error(held_reason(app_state) or setup, 409, accepted=False)


def migrating_error(drive_root: Any) -> JSONResponse | None:
    """The write doors' 503 while the boot import owns the store (P1), else ``None``."""
    from ouroboros.store import migrating

    if not migrating(drive_root):
        return None
    return json_error("the task store is importing; retry shortly", 503, reason_code="migrating")


def json_exception(exc: BaseException, status: int | None = None, *, context: str = "", **extra: Any) -> JSONResponse:
    """Answer an exception as JSON. Without an explicit status it is an unexpected
    failure, recorded here once with its stack (#1138); a caller that chooses a status
    is giving a deliberate answer, which is not a crash report."""
    if status is None:
        logging.getLogger(__name__).error(context or "Unhandled gateway request failure", exc_info=exc)
        status = 500
    return json_error(str(exc), status, **extra)


def public_attachments(task: dict) -> dict:
    """The staged files as a creation answer (accepted or 422) names them, the same as the task's own record does."""
    from ouroboros.artifacts import public_file_field

    return {key: public_file_field(key, task[key])
            for key in ("attachment_manifest", "attachment_manifest_ref") if key in task}


def stage_initial_task_attachments(
    drive_root: pathlib.Path,
    task_id: str,
    attachments: list,
    *,
    allow_partial: bool,
    room: tuple,
) -> tuple[list, JSONResponse | None]:
    """Stage one API task's complete manifest or return its atomic refusal. Its files keep the word of the recipient
    its work starts on (``vision_media_recipient.admitted_to``): the saved choice of ``room``, ``(data root, chat)``."""

    from ouroboros.artifacts import (
        attachment_manifest_has_rejections,
        remove_staged_attachments,
        stage_task_attachments,
    )

    try:
        if attachments:
            from ouroboros.composer_cognition import accepted_room_attachment_route
            from ouroboros.route_choice import live_route_scope
            from ouroboros.tools.vision_media_recipient import admitted_to

            with live_route_scope() as read:
                word = admitted_to(accepted_room_attachment_route(*room, read=read))
            attachments = [{**item, **word} for item in attachments]
        manifest = stage_task_attachments(drive_root, task_id, attachments)
    except Exception as exc:
        return [], json_exception(exc, 503)
    if not attachment_manifest_has_rejections(manifest) or allow_partial:
        return manifest, None
    remove_staged_attachments(manifest)
    return manifest, JSONResponse({
        "ok": False,
        "task_id": task_id,
        "status": "rejected",
        "reason_code": "attachment_admission_rejected",
        "error": (
            "Task was not scheduled because one or more declared attachments "
            "could not be staged and this request asked for atomic admission "
            "(allow_partial_attachments=false). Retry with corrected "
            "attachments, or omit the flag to stage the good ones partially."
        ),
        **public_attachments({"attachment_manifest": manifest}),
    }, status_code=422)


def _normalize_deadline_at(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("deadline_at must be an ISO-8601 datetime") from exc
    if parsed.tzinfo is None:
        raise ValueError("deadline_at must include a timezone offset or Z")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def task_time_limits(body: dict, raw_metadata: dict) -> dict:
    """Keep the submit-anchored calendar limit separate from the execution duration.

    ``deadline_at`` wins; otherwise legacy ``timeout_sec``/``timeout`` becomes a calendar
    deadline counted from submission (queue included). ``execution_timeout_sec`` never
    creates a deadline: it is the pause-excluded execution budget, absent/0 = no limit.
    """
    deadline = _normalize_deadline_at(body.get("deadline_at") or raw_metadata.get("deadline_at") or "")
    try:
        timeout = float(body.get("timeout_sec") or body.get("timeout") or 0)
    except (TypeError, ValueError):
        timeout = 0.0
    if not deadline and timeout > 0:
        deadline = datetime.fromtimestamp(time.time() + timeout, timezone.utc).isoformat().replace("+00:00", "Z")
    limits: dict = {"deadline_at": deadline}
    if "execution_timeout_sec" in body:
        raw = body["execution_timeout_sec"]
        try:
            execution = float(raw) if not isinstance(raw, bool) else math.nan
        except (TypeError, ValueError, OverflowError):
            execution = math.nan
        if not math.isfinite(execution) or execution < 0:
            raise ValueError("execution_timeout_sec must be a finite non-negative number (0 adds no limit)")
        limits["execution_timeout_sec"] = execution
    return limits


__all__ = (
    "coerce_bool", "coerce_int", "iter_jsonl_objects", "json_error", "json_exception", "task_time_limits",
    "read_rotated_jsonl_entries", "request_json_or", "request_drive_root", "request_repo_dir",
    "stage_initial_task_attachments", "public_attachments", "run_sync_to_completion", "settle_to_completion",
)
