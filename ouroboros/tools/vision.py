"""Vision LLM tools for browser screenshots and uploaded images."""

from __future__ import annotations

import hashlib
import logging
import pathlib
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.config import (
    NESTED_SETTLEMENT_MARGIN_SEC,
    resolve_effort,
)
from ouroboros.deadline_utils import main_transport_timeout_sec, task_execution_window_sec
from ouroboros.image_preparation import EXPLICIT_IMAGE_MAX_BYTES as _VLM_MAX_PROVIDER_BYTES
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read
from ouroboros.model_wait import current_model_wait, model_waitable
from ouroboros.utils import emit_cognitive_operation_event
from ouroboros.observability import new_call_id

log = logging.getLogger(__name__)


def _vision_deadline_kwargs(ctx: Any) -> dict:
    from ouroboros.task_pacing import effective_finalization_reserve_sec
    from ouroboros.tools.shell_process import turn_stop_reader

    metadata = getattr(ctx, "task_metadata", {})
    return {"_deadline_at": metadata.get("deadline_at") if isinstance(metadata, dict) else None,
            "_deadline_ts": getattr(ctx, "deadline_ts", None),
            "_finalization_reserve": effective_finalization_reserve_sec(ctx),
            "_execution_ctx": ctx,
            "_turn_stop": turn_stop_reader(ctx)}


def _get_llm_client():
    """Lazy-import LLMClient to avoid circular imports."""
    from ouroboros.llm import LLMClient
    return LLMClient()


class _ProviderCapExceeded(ValueError):
    """The bytes are a valid image that still exceeds the VLM provider's payload cap —
    a provider limit (``VLM_ERROR``, like the base64 path), not a bad argument."""


def _refuse(ctx: Any, message: str, code: str = "TOOL_ARG_ERROR") -> str:
    """Publish a refusal this module AUTHORS as a typed result; text unchanged.

    The registry types a string result by its first-line typed marker (the
    warning sign plus an UPPER_SNAKE code), so identifier-less prose (``⚠️ File not found: x.png``) was recorded
    as ``status=ok`` even though the producer already knew it had failed. Both
    codes used here carry ``status="error"``. Refusal text authored by a POLICY
    owner (``_read_file_parity_block``, ``protected_artifacts``) is NOT routed
    here: it already carries its own typed marker and the adapter types it
    ``blocked``. Outside a registry invocation — the host's same-round
    auto-attach caller in ``loop_tool_execution`` — there is no active sidecar
    slot and no sidecar attribute on the ctx, so this publish is a no-op there.
    """
    return _publish_tool_result(ctx, ToolResult(status="error", code=code, text=message))


def _vision_phase(ctx: ToolContext, operation_id: str, phase: str) -> None:
    """Every VLM phase is attributed to the same task attempt as the operation it measures."""
    emit_cognitive_operation_event(getattr(ctx, "event_queue", None), task_id=getattr(ctx, "task_id", ""),
                                   operation_id=operation_id, phase=phase, kind="vlm",
                                   task_attempt=getattr(ctx, "task_attempt", None))


def _send_vision_query(ctx: ToolContext, client: Any, operation_id: str, *, model: str, prompt: str,
                       images: list, **options: Any) -> tuple[str, dict]:
    """Send a prepared query with the shared bounds, then record completion and usage."""
    text, usage = _vision_query_with_timeout(
        client, prompt=prompt, images=images, model=model, **options,
        reasoning_effort=resolve_effort("task"),
        # Reprepare deep-copies the request. Keep the live task and its locks in the parent's closure.
        _read_controls=lambda: _vision_deadline_kwargs(ctx),
    )
    _vision_phase(ctx, operation_id, "finished")
    _emit_usage(ctx, usage, model)
    return text, usage


def _analyze_screenshot(ctx: ToolContext, prompt: str = "Describe what you see in this screenshot. Note any important UI elements, text, errors, or visual issues.", model: str = "") -> str:
    """Analyze the last browser screenshot via VLM."""
    b64 = ctx.browser_state.last_screenshot_b64
    if not b64:
        return _refuse(
            ctx,
            "⚠️ No screenshot available. "
            "First call browse_page(output='screenshot') or browser_action(action='screenshot').",
            "TOOL_ERROR",
        )

    try:
        client = _get_llm_client()
        shot = [{"base64": b64, "mime": "image/png"}]  # the screenshot as the transcript holds it
        vlm_model, options = _select_vlm_route(client, model, ctx=ctx, images=shot)
        if not vlm_model:
            return _no_image_route(ctx, client, model, shot)
        operation_id = new_call_id("vlm_analysis")
        _vision_phase(ctx, operation_id, "started")
        images = [_image_payload_from_base64(b64, "image/png")]
        text, usage = _send_vision_query(ctx, client, operation_id, model=vlm_model, prompt=prompt, images=images, **options)
        return _vlm_response(text, usage)
    except Exception as e:
        from ouroboros.llm_claudexor import propagate_model_error
        if "operation_id" in locals():
            _vision_phase(ctx, operation_id, "failed")
        propagate_model_error(e)
        log.warning("analyze_screenshot failed: %s", e, exc_info=True)
        return _vlm_failure(ctx, "VLM_ANALYSIS_FAILED", e, locals().get("vlm_model") or model,
                            [*locals().get("shot", ()), *locals().get("images", ())])


_VLM_MAX_FILE_BYTES = 20 * 1024 * 1024


def _vlm_response(text: str, usage: dict) -> str:
    """Keep the host's disclosure even when the model omits it from its answer."""
    note = (usage.get("_vision_query_receipt") or {}).get("note")
    return "\n\n".join(part for part in (note, text or "(no response from VLM)") if part)


def _vision_query_with_timeout(client: Any, *, model_role: str = "vision",
                               processing_preference: Optional[str] = None, **kwargs: Any) -> tuple[str, dict]:
    """The parent owns the file binding across waits; each child sees just one prepared attempt."""
    waiter = current_model_wait()
    if waiter is None or not kwargs.get("media"):
        return _vision_query_attempt(client, model_role=model_role, processing_preference=processing_preference, **kwargs)
    from ouroboros.lead_fact import wait_card_switched
    from ouroboros.tools.vision_media import repin_required_originals
    from ouroboros.vision_image_limits import own_lane_without_media

    held = waiter.overrides.get(model_role)

    def prepare(values):
        nonlocal held
        if wait_card_switched(waiter, model_role, held):
            choice = waiter.overrides[model_role]
            if all(values.get(key) == value for key, value in choice.items()):
                held = choice
                if not own_lane_without_media(values.get("model", ""), bool(values.get("use_local"))):
                    values["media"] = repin_required_originals(
                        values["media"], choice["model"], choice["model_account_override"])
        return values

    with waiter.register_reprepare(model_role, prepare):
        return _vision_query_attempt(client, model_role=model_role, processing_preference=processing_preference, **kwargs)


@model_waitable(client_parameter="client")
def _vision_query_attempt(client: Any, *, model_role: str = "vision",
                          processing_preference: Optional[str] = None,
                          processing_connection: tuple[str, str] | None = None,
                          follow_settings_slot: bool = True, **kwargs: Any) -> tuple[str, dict]:
    """Run one Vision send in a tracked child, subject to the parent's clocks."""
    from ouroboros.provider_models import provider_for_model
    from ouroboros.deadline_utils import dispatch_window_end_ts, dispatch_window_remaining_sec, utc_now
    from ouroboros.tools.vision_media import MediaRecipientChanged
    from ouroboros.tools.vision_process import run_vision_child
    from ouroboros.vision_image_limits import own_lane_without_media

    model, local = kwargs.get("model", ""), bool(kwargs.get("use_local"))
    if kwargs.get("media") and (lane := own_lane_without_media(model, local)):
        raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: our {lane} lane carries no video, audio or PDF original; nothing was sent")
    subscription = provider_for_model(model, use_local=local) == "claudexor"
    if read_controls := kwargs.pop("_read_controls", None):
        kwargs.update(read_controls())  # fresh deadlines and Stop reader on every attempt
    stop = kwargs.pop("_turn_stop", None)
    if not subscription and stop is not None:
        kwargs["stop"] = stop

    # The outer tool wait reserves finalization from both explicit task bounds. End the send two margins
    # earlier, at the same instant in the child, even after start-up, admission or a repair (#572).
    reserve = 2 * NESTED_SETTLEMENT_MARGIN_SEC + float(kwargs.pop("_finalization_reserve", 0) or 0)
    end = dispatch_window_end_ts(deadline_at=kwargs.pop("_deadline_at", None),
                                 deadline_ts=kwargs.pop("_deadline_ts", None), reserve_sec=reserve)
    window, cutoff = _execution_bounds(kwargs.pop("_execution_ctx", None), utc_now().timestamp(), reserve)
    if cutoff is not None:
        # A subscription checks the send cutoff only up to its first create, never on rejoin or poll.
        end = cutoff if end is None else min(end, cutoff)

    # Only a task clock or an explicit bound on a direct call ends the process. The ordinary transport
    # timeout belongs to each socket operation on the selected route, never to the whole viewing.
    if end is not None:
        remaining = dispatch_window_remaining_sec(deadline_ts=end)
        window = remaining if window is None else min(window, remaining)
        kwargs["caller_dispatch_deadline_ts"] = end
    explicit = kwargs.get("timeout")
    if explicit is None:
        kwargs["timeout"] = main_transport_timeout_sec(model, end, use_local=local)
    elif not subscription:
        window = float(explicit) if window is None else min(window, float(explicit))
    if window is not None and window <= 0:
        raise TimeoutError("VLM task execution window exhausted before child dispatch")
    child_timeout = None if window is None else window + NESTED_SETTLEMENT_MARGIN_SEC
    child_end = None if end is None else end + NESTED_SETTLEMENT_MARGIN_SEC
    if processing_connection:
        kwargs["processing_connection"] = processing_connection
    return run_vision_child(child_timeout=child_timeout, child_end_ts=child_end, subscription=subscription,
                            model_role=model_role, processing_preference=processing_preference, **kwargs)


def _execution_bounds(ctx: Any, opened: float, reserve: float) -> tuple[Optional[float], Optional[float]]:
    """Count system sleep from the task's original start, retaining the frame's pause credits.
    Only an explicit task budget also reserves finalization and settlement from execution time."""
    from ouroboros.config import explicit_execution_timeout_sec
    from ouroboros.deadline_utils import execution_window_bounds
    from ouroboros.model_wait import explicit_execution_window_remaining

    owner = getattr(ctx, "model_wait_context", None) or current_model_wait()
    if (owner is not None and owner.owner_control is None
            and (ctx is None or owner.task_id == str(getattr(ctx, "task_id", "") or ""))):
        left, end = execution_window_bounds(owner, opened)
        if left is None:
            return None, None  # includes conversation turns exempt from the project ceiling
        metadata = getattr(ctx, "task_metadata", None)
        if isinstance(metadata, dict) and explicit_execution_timeout_sec(metadata) is not None:
            return left - reserve, end - reserve
        return left, end
    left = explicit_execution_window_remaining(ctx)
    window = _vision_execution_window() if left is None else left - reserve
    return window, None if window is None else opened + window


def _vision_execution_window() -> Optional[float]:
    # A conversation lane can be exempt from the project ceiling. Only an unowned call or a custom
    # controller with no task clock uses the installation's fallback.
    owner = current_model_wait()
    return owner.execution_window_remaining() if owner is not None and owner.owner_control is None else task_execution_window_sec()


def _vision_tool_timeout(ctx: Any, tool_args: dict | None) -> Optional[float]:
    """All routes share the task's clocks, even if the owner switches routes during this call."""
    window = _vision_execution_window()
    return None if window is None else window + (2 * NESTED_SETTLEMENT_MARGIN_SEC)


def _path_is_under(path: "pathlib.Path", root: "pathlib.Path") -> bool:
    """Return True if a resolved path is root itself or a descendant."""
    try:
        path.relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _downscale_image_for_vlm(raw: bytes, mime: str) -> Tuple[bytes, str]:
    """Compatibility wrapper for the shared, detail-preserving byte preparer."""
    payload = _image_payload_from_bytes(raw, mime)
    import base64
    return base64.b64decode(payload["base64"]), payload["mime"]


def _image_payload_from_bytes(raw: bytes, mime: str) -> Dict[str, str]:
    import base64
    from ouroboros.image_preparation import ImagePayloadTooLarge, prepare_image_bytes

    try:
        prepared = prepare_image_bytes(raw, max_bytes=_VLM_MAX_PROVIDER_BYTES)
    except ImagePayloadTooLarge as exc:
        raise _ProviderCapExceeded(str(exc)) from exc
    return {"base64": base64.b64encode(prepared.data).decode(), "mime": prepared.mime, "note": prepared.note,
            "_attachment_image": "recovered" if prepared.recovered else "original" if prepared.data == raw else "prepared"}


def _image_payload_from_base64(image_base64: str, mime: str) -> Dict[str, str]:
    import base64

    try:
        raw = base64.b64decode(image_base64, validate=True)
    except Exception as exc:
        raise ValueError("IMAGE_UNDECODABLE: invalid base64 image") from exc
    return _image_payload_from_bytes(raw, mime)


def _no_image_route(ctx: Any, client: Any, requested_model: str = "", images: Any = ()) -> str:
    """Typed refusal when no route can take the image, naming why each was passed over.

    ``VLM_NO_VISION_MODEL`` means every candidate is confirmed unable (its own
    metadata says no, our own lane cannot carry images, or its route refused this
    image earlier in the task), with the source; an unknown route is never refused
    here because it is called."""
    from ouroboros.vision_routing import describe_passed_over

    _model, passed_over = _vlm_route(client, requested_model, ctx=ctx, images=images)
    if not passed_over:
        text = ("⚠️ VLM_NO_MODEL: no model is configured that could analyze the image. Name one with "
                "vlm_query(model=...), or ask the owner to configure a vision, light or main model.")
    else:
        text = ("⚠️ VLM_NO_VISION_MODEL: no configured route can take this image: "
                f"{describe_passed_over(passed_over)}. Inspect the page as TEXT/DOM (browse_page "
                "output='html' or 'text'), name a model that accepts images with vlm_query(model=...), "
                "or ask the owner to configure a vision model.")
    return _refuse(ctx, text, code="VLM_ERROR")


def _vlm_failure(ctx: Any, label: str, error: BaseException, model: str, images: Any = ()) -> str:
    """Typed VLM failure with the provider's own status and code from the call's capture.

    A refusal by the chosen route is the route's answer, shown as is and never
    retried here; a completed one (400/422, 404/415) is remembered for this task, so
    neither a VLM call nor a Main send gives these images to that route again."""
    from ouroboros.vision_routing import query_image_digests, record_image_refusal
    from ouroboros.vision_image_limits import prepare_query_images, refusal_identity

    def prepared_digests(route: str) -> list:
        try:
            return query_image_digests(prepare_query_images(images, route))
        except (OSError, ValueError):  # a refusal record never replaces the typed failure
            return query_image_digests(images)

    capture = getattr(error, "physical_attempt_capture", None)
    model, refusal, digests = refusal_identity(error, model, prepared_digests)
    if refusal is not None:
        record_image_refusal(getattr(ctx, "_accumulated_usage", None), model, digests,
                             {**refusal, "via": "vlm", "model": str(model or ""), "images": 1})  # a call sends one
    status = getattr(capture, "provider_status_code", None) or getattr(error, "status_code", None)
    meta = {
        "model": str(model or ""),
        "provider_status_code": status if isinstance(status, int) and not isinstance(status, bool) else None,
        "provider_code": str(getattr(capture, "provider_code", "") or ""),
        "provider_error": str(getattr(capture, "provider_error", "") or "")[:500],
    }
    # The typed error's own sanitized projection (provider_code, parameter) when it has one.
    display = getattr(error, "display_message", None)
    return _publish_tool_result(ctx, ToolResult(
        status="error", code="VLM_ERROR",
        text=f"⚠️ {label}: {display if isinstance(display, str) and display else error}",
        meta={key: value for key, value in meta.items() if value not in (None, "")},
    ))


def _vision_capable_slot_candidates(client: Any, ctx: Any = None) -> List[Tuple[str, bool]]:
    """Configured routes that may serve a VLM sub-call, most-local/cheapest first
    (active task model -> vision -> light -> main -> fallback chain). Reviewer/scope slots
    are deliberately NOT poached. De-duplicated, order-preserving, empties dropped."""
    from ouroboros.route_choice import following_route
    from ouroboros.vision_routing import acting_candidate, candidate_routes, chain_candidates

    # Each candidate as it routes: the image policy passes over one on our local lane.
    out: list = [acting_candidate(ctx), following_route("vision"), following_route("light")]
    try:
        out.append(following_route("main", client))
    except Exception:
        pass
    return candidate_routes([*out, following_route("main"), *chain_candidates()], set())


def _route_refused(ctx: Any, model: str, images: Any, *, alone: bool = True) -> str:
    """Why ``model``'s route may not be sent ``images`` (a server engine without Media sharing and a frame of the
    owner's file, its known limits, or its refusal in this task), or "". One image ``alone`` is barred only by its own
    refusal (``vision_routing.refusal_check``)."""
    from ouroboros.tools.view_media import unshared_picture
    from ouroboros.vision_image_limits import prepare_query_images
    from ouroboros.vision_routing import query_image_digests, refusal_check

    if why := unshared_picture(images, model, "vision"):
        return why
    try:
        prepared = prepare_query_images(images, model)
    except (OSError, ValueError) as exc:  # this route's known limits cannot carry the image
        return f"this image could not be prepared for the route's known limits: {exc}"
    check = refusal_check(getattr(ctx, "_accumulated_usage", None), query_image_digests(prepared),
                          alone=alone and len(prepared) == 1)
    return check(model) if check else ""


def _vlm_route(client: Any, requested_model: str = "", *, ctx: Any = None,
               images: Any = ()) -> Tuple[str, List[Tuple[str, str]]]:
    """Choose an image route and report passes. A wait choice, explicit name or saved Vision model can try despite
    negative catalog metadata, never despite an earlier refusal for these pixels; one image alone may go where a
    refusal was not certainly its own, at once when that route was named, else when no other is left. Otherwise prefer
    a confirmed route over an unknown among active/Vision/Light/Main/fallback, passing over routes known to lack image
    input. Local-only work can use its own wait or a named or saved route that runs here."""
    from ouroboros.route_choice import model_role_slot_override
    from ouroboros.route_rules import here_only, keeps_local
    from ouroboros.vision_routing import choose_image_model

    def refused(model, alone=True):
        return _route_refused(ctx, model, images, alone=alone)
    wait = current_model_wait()
    override = wait.overrides.get("vision") if wait is not None else None
    if override:
        if override.get("use_local"):
            return "", [(str(override["model"]), "our local llama.cpp transport lane cannot carry images")]
        return choose_image_model([(override["model"], False)], (), refused=refused)
    requested = str(requested_model or "").strip()
    if requested:
        if not requested.endswith(" (local)") and keeps_local(ctx, requested, False):
            return "", [(requested, "this work's routing rules keep it on this computer")]
        return choose_image_model([requested], (), refused=refused)
    explicit = model_role_slot_override({"model_role": "vision"})  # None: the slot is empty and follows Main
    if explicit is not None and keeps_local(ctx, *explicit):  # the slot every work shares: not this one's
        return "", [(explicit[0], "this work's routing rules keep it on this computer")]
    other = () if here_only(ctx) else _vision_capable_slot_candidates(client, ctx)
    chosen = choose_image_model([explicit or ""], other, refused=lambda model: refused(model, alone=False))
    return chosen if chosen[0] else choose_image_model([explicit or ""], other, refused=refused)


def _resolve_vlm_model(client: Any, requested_model: str = "", *, ctx: Any = None, images: Any = ()) -> str:
    """The model an image sub-call uses, or "" when no route can take the image."""
    return _vlm_route(client, requested_model, ctx=ctx, images=images)[0]


def _select_vlm_route(client: Any, requested_model: str = "", *, ctx: Any = None,
                      images: Any = ()) -> Tuple[str, Dict[str, Any]]:
    """Resolve the VLM model and capture its Settings slot binding in one coherent snapshot."""
    from ouroboros.llm_helper_window import capture_vision_slot_options
    from ouroboros.route_choice import live_route_scope

    with live_route_scope():
        vlm_model = _resolve_vlm_model(client, requested_model, ctx=ctx, images=images)
        if not vlm_model:
            return "", {}
        return vlm_model, capture_vision_slot_options(
            vlm_model, requested_model=requested_model, waiter=current_model_wait())


def _allowed_file_roots(ctx: Any = None, *, include_user_files: bool = True) -> List["pathlib.Path"]:
    """Roots a VLM file_path may be read from: the uploads dir + skill state PLUS
    every resource root the ACTIVE PROFILE can already read via read_file. The
    profile roots are derived from the ONE ``_POLICY`` matrix,
    ``profile_readable_root_paths``, instead of a hand-maintained private list
    that drifted: view_image could not see subagent_projects/deliverables while
    verify could — the wave3 r8/r9 copy-shuffle. The existing image-specific
    roots also participate in independent admission, before home confinement, as
    does a native review episode's own scratch (``native_episode_scratch``).
    ``view_image`` stays image-only with a fail-closed MIME
    sniff + size cap, and a path admitted only through the user_files home root
    still clears the user_files secret/runtime guards
    (``_user_files_only_admission_block``). Never arbitrary filesystem paths."""
    from ouroboros.config import DATA_DIR
    from ouroboros.tool_access import canonical_data_root

    try:
        _base = canonical_data_root(ctx)
    except (AttributeError, TypeError, ValueError):
        _base = pathlib.Path(DATA_DIR).resolve()
    # uploads PLUS skill job/state outputs (state/skills/<name>/jobs/...): trusted
    # local files the agent's OWN reviewed skills produce (e.g. computer-use
    # screenshots). Per-path secret/owner-state and protected-artifact guards
    # still apply after admission; these roots do not bypass those checks.
    roots = [_base / "uploads", _base / "state" / "skills"]
    if ctx is not None:
        if scratch := (getattr(ctx, "task_metadata", None) or {}).get("native_episode_scratch"):
            roots.append(pathlib.Path(scratch).resolve())  # a native review episode's own frames (removed at its end)
        try:
            from ouroboros.tools.registry import active_repo_dir_for
            roots.append(pathlib.Path(active_repo_dir_for(ctx)).expanduser().resolve())
        except Exception:
            pass
        try:
            from ouroboros.tool_access import profile_readable_root_paths
            roots.extend(path for label, path in profile_readable_root_paths(ctx)
                         if include_user_files or label != "user_files")
        except Exception:
            # Fail-soft to the historical fixed set (artifact roots) so a
            # matrix-resolution hiccup never blinds the tool entirely.
            for _root in ("artifact_store", "task_drive"):
                try:
                    from ouroboros.tool_access import resource_root_path
                    roots.append(pathlib.Path(resource_root_path(ctx, _root)).expanduser().resolve())
                except Exception:
                    pass
    return roots


def _user_files_only_admission_block(ctx: Any, fp: "pathlib.Path") -> str:
    """When ``fp`` is admitted ONLY through the user_files home root (not by any
    narrower root such as the workspace/artifact/task/orchestrator roots), the
    user_files confinement guards still apply — the same secret/credential/
    runtime-overlap rules read_file enforces on that root. Empty = no objection."""
    try:
        from ouroboros.tool_access import (
            resource_root_path,
            user_files_path_block_reason,
        )
        import pathlib as _pl

        try:
            home = _pl.Path(resource_root_path(ctx, "user_files")).resolve(strict=False)
        except Exception:
            return ""  # profile has no user_files root — nothing to guard here
        if not _path_is_under(fp, home):
            return ""
        for root in _allowed_file_roots(ctx, include_user_files=False):
            if _path_is_under(fp, root):
                return ""  # admitted by a narrower root in its own right
        # operation="read" keeps SC-6 read_file parity: root reads of the owner
        # home are location-authorized only (capinv-447 / В23=A).
        reason = user_files_path_block_reason(ctx, fp, operation="read")
        if reason:
            return f"⚠️ USER_FILES_PATH_BLOCKED: user_files path blocked: {reason}"
    except Exception:
        return ""
    return ""


def _read_file_parity_block(ctx: Any, fp: "pathlib.Path") -> str:
    """Per-path guards mirroring the read_file stack on the matrix-derived roots
    (SC-6). Deriving admission roots from ``profile_readable_root_paths``
    admitted the user_files home, the WHOLE runtime-data drive, and system_repo
    — roots where read_file enforces per-path rules BEYOND root membership: the
    user_files runtime confinement, skill owner state and the project-store guard. Root admission
    alone would let an image/PDF/video path in where read_file refuses it. ONE
    helper shared by vision (view_image / vlm_query) and media (ocr_pdf /
    extract_video_frames) so the two consumers cannot drift. Empty = no
    objection. Each guard is best-effort (the same fail-soft stance the
    existing admission guards take); the root confinement stays the floor."""
    block = _user_files_only_admission_block(ctx, fp)
    if block:
        return block
    if ctx is None:
        return ""
    from ouroboros.tools.core_file_tools import _runtime_data_read_block

    return _runtime_data_read_block(ctx, fp)


def _canonical_task_source(ctx: Any, fp: "pathlib.Path", raw: bytes) -> bool:
    """Whether ``fp`` is a digest-named source in a task's canonical store: write-once, it outlives
    execution drives and the age sweep of ``uploads/views``, so it stays its own lasting address."""
    from ouroboros.tool_access import canonical_data_root

    try:
        parts = fp.relative_to(canonical_data_root(ctx) / "task_results" / "artifacts").parts
    except (AttributeError, TypeError, ValueError):
        return False
    return (len(parts) == 4 and parts[1] == "source_handles"
            and f"-{hashlib.sha256(raw).hexdigest()}." in parts[3])


def _load_local_image_payload(ctx: ToolContext, file_path: str, *, retain_original: bool = False) -> Tuple[Optional[Dict[str, str]], str]:
    """Validate a LOCAL image path against the SAME trust boundary the agent already
    holds via read_file/run_command (allowed roots + protected-artifact read_bytes
    policy + size cap), then return a validated, detail-preserving image
    payload ``{"base64", "mime"}``. On any rejection returns ``(None, message)``.
    LOCAL FILES ONLY — no URL, no base64 (no new exfiltration surface). Shared by
    vlm_query(file_path=...) and view_image so both enforce identical checks.
    A relative path means the caller's active workspace (read_file's default root), never the
    process working directory: that is the serving checkout, whose same-named file
    would answer for the task's. A workspace that cannot be named refuses. An absent
    path inside the admitted roots is a discovery miss (typed warning, no image),
    reported only after every admission guard; size/read/MIME failures stay errors."""
    import pathlib
    fp = pathlib.Path(file_path).expanduser()
    if not fp.is_absolute():
        try:
            from ouroboros.tools.registry import active_repo_dir_for
            fp = pathlib.Path(active_repo_dir_for(ctx)).expanduser() / fp
        except Exception as e:
            return None, _refuse(ctx, (
                f"⚠️ Relative image path {file_path!r} has no active workspace to resolve against: {e}. "
                "Name the image by its absolute path."
            ))
        if not fp.is_file() and len(parts := pathlib.Path(file_path).parts) == 2 and parts[0] == "attachments":
            from ouroboros.tools.media import _resolve_local_file

            staged, _ = _resolve_local_file(ctx, file_path, max_bytes=_VLM_MAX_FILE_BYTES)
            if staged is not None:
                fp = staged
    fp = fp.resolve()
    from ouroboros.tools.core_file_tools import reads_outside_roots
    if not (any(_path_is_under(fp, root) for root in _allowed_file_roots(ctx)) or reads_outside_roots(ctx, fp)):
        return None, _refuse(ctx, (
            f"⚠️ file_path must be inside the uploads directory, the skill-state tree "
            f"(state/skills), or a resource root this profile can read "
            f"(workspace / artifact_store / task_drive / subagent_projects / "
            f"deliverables / user files). Resolved path: {fp}. Use read_file for other paths."
        ))
    _pp_block = _read_file_parity_block(ctx, fp)
    if _pp_block:
        return None, _pp_block
    # Honor the task protected-artifact policy: a workspace file may still be a
    # black-box protected artifact whose bytes must not be read (same contract as
    # read_file / query_code — block_reason_for_path with operation "read_bytes").
    try:
        from ouroboros.protected_artifacts import block_reason_for_path
        _artifact_block = block_reason_for_path(ctx, fp, "read_bytes")
    except Exception:
        _artifact_block = ""
    if _artifact_block:
        return None, _artifact_block
    if not fp.exists():
        return None, _publish_tool_result(ctx, ToolResult(status="ok", code="LEGACY_WARNING", text=(
            f"⚠️ FILE_NOT_FOUND: image file not found: {file_path} (resolved: {fp}).")))
    if fp.stat().st_size > _VLM_MAX_FILE_BYTES:
        return None, _refuse(
            ctx, f"⚠️ File too large ({fp.stat().st_size} bytes). Max {_VLM_MAX_FILE_BYTES} bytes."
        )
    try:
        raw = fp.read_bytes()
    except Exception as e:
        return None, _refuse(ctx, f"⚠️ Failed to read image file: {e}")
    source_path = str(fp)
    from ouroboros.tools.view_media import cut_source
    if retain_original and not _canonical_task_source(ctx, fp, raw) and not cut_source(fp, hashlib.sha256(raw).hexdigest()):
        # Retain the admitted bytes BEFORE decoding/conversion, even on refusal. A frame or a page keeps its own
        # address: the record of its source lies beside it.
        from ouroboros.image_preparation import retain_original as retain
        from ouroboros.tool_access import canonical_data_root
        try:
            source_path = str(retain(canonical_data_root(ctx) / "uploads" / "views", raw, fp.name))
        except OSError:
            log.warning("Could not retain image original; source stays at %s", fp, exc_info=True)
    from ouroboros.image_preparation import image_mime
    try:
        payload = _image_payload_from_bytes(raw, image_mime(raw))
        payload["input_path"] = str(fp)
        payload["source_sha256"] = hashlib.sha256(raw).hexdigest()
        if retain_original:
            payload["source_path"] = source_path
        return payload, ""
    except _ProviderCapExceeded as e:
        return None, _refuse(ctx, f"{e}. Original: {source_path}", code="VLM_ERROR")
    except ValueError as e:
        return None, _refuse(ctx, f"⚠️ Not a supported image representation: {e}. Original: {source_path}")


def _vision_file_reply(ctx: ToolContext, reply: str, by: str, *, source: dict, access: str) -> str:
    evidence = {key: source[key] for key in ("source_path", "source_sha256", "coverage", "reason_code", "other")
                if key in source}
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=reply, meta={"attachment_delivered": {
        **evidence, "access": access, "by": by, **({"other": True} if access == "sample" else {})}}))


def _accepted_pixels(previous_attempt: Any, receipt: dict) -> frozenset:
    """vlm_query sends one image at most: its digest in a new settled physical candidate, or nothing when unproven."""
    from ouroboros.usage_accounting import last_physical_attempt_capture
    from ouroboros.vision_routing import candidate_images

    capture = last_physical_attempt_capture()
    if capture is None or capture.attempt_id == previous_attempt or capture.state != "settled":
        return frozenset()
    pixels = candidate_images(capture) or frozenset()
    prepared = frozenset(receipt.get("digests") or ())
    return pixels if len(pixels) == 1 and (not prepared or prepared == pixels) else frozenset()


def _accepted_by(receipt: dict) -> str:
    """The model the dispatched request was prepared for (``LLMClient.vision_query``'s receipt), never a guess; a
    Claudexor one only when its reply proved it (``llm_claudexor_inputs.accepted_recipient``)."""
    from ouroboros.provider_models import provider_for_model

    sent_to = str(receipt.get("model") or "")
    claudexor = bool(sent_to) and provider_for_model(sent_to, use_local=False) == "claudexor"
    return "" if claudexor and not receipt.get("recipient") else sent_to


def _picture_evidence(ctx: ToolContext, image: dict, pixels: frozenset) -> Tuple[dict, str]:
    """``(source, access)`` of a whole local picture: its original only when the file's own bytes went out, converted
    neither here nor by the send."""
    from ouroboros.context_images import admitted_path
    from ouroboros.vision_routing import query_image_digests

    form = image.get("_attachment_image")
    source = {"source_path": admitted_path(getattr(ctx, "messages", None), image["input_path"]),
              "source_sha256": image["source_sha256"], "other": True}
    if form == "original" and pixels == frozenset(query_image_digests([image])):
        return source, "original"
    return {**source, "reason_code": "image_recovered" if form == "recovered" else "image_prepared"}, "sample"


def _vlm_query(ctx: ToolContext, prompt: str, image_url: str = "", image_base64: str = "", image_mime: str = "image/png",
               file_path: str = "", model: str = "") -> str:
    """Analyze one image from uploads file_path, public URL, or base64; a video, audio or PDF
    file_path goes as its original bytes to the one chosen route (``vision_media``)."""
    if not image_url and not image_base64 and not file_path:
        return _refuse(ctx, "⚠️ Provide one of: file_path, image_url, or image_base64.")
    from ouroboros.tools.vision_media import (
        MediaRecipientChanged, load_media_original, no_media_route, pin_required_original,
    )
    from ouroboros.tools.vision_media_recipient import chosen_vision_recipient
    from ouroboros.tools.view_media import picture_source, vision_cut_source
    from ouroboros.usage_accounting import last_physical_attempt_capture

    chosen: Dict[str, str] = {}

    def route(kind: str, mime: str) -> str:  # decided before the original is read, encoded or handed to a child
        held, why = chosen_vision_recipient(ctx, model, kind=kind, mime=mime)
        chosen.update(held)
        return why

    media, refused = load_media_original(ctx, file_path, route) if file_path else (None, "")
    if refused:
        return refused
    images: List[Dict[str, Any]] = []
    options = {}
    source: dict = {}
    try:
        if media is not None:
            source = vision_cut_source(ctx, media.path, media.sha256)
            vlm_model, basis = chosen["model"], chosen["basis"]
            # The destination chosen before the read (endpoint, key or account) is the only one the child sends to;
            # its dispatch refuses another (``vision_media.bind_projected_originals``).
            part = pin_required_original(media.part, vlm_model, chosen["key"])
            if part is None:
                return no_media_route(ctx, media, f"the connection of {vlm_model} ({basis}) could not be confirmed")
            options["media"] = [part]
        elif file_path:
            payload, err = _load_local_image_payload(ctx, file_path)
            if err:
                return err
            source = picture_source(payload)
            images.append(payload)
        elif image_url:
            images.append({"url": image_url})
        else:
            images.append(_image_payload_from_base64(image_base64, image_mime))

        if "account" in chosen:
            options["model_account_override"] = chosen["account"]
        client = _get_llm_client()
        if options.get("media"):
            vlm_model = chosen["model"]
        else:
            vlm_model, route_opts = _select_vlm_route(client, model, ctx=ctx, images=images)
            if not vlm_model:
                return _no_image_route(ctx, client, model, images)
            options.update(route_opts)
        operation_id = new_call_id("vlm_query")
        _vision_phase(ctx, operation_id, "started")
        previous_attempt = getattr(last_physical_attempt_capture(), "attempt_id", None)
        text, usage = _send_vision_query(
            ctx, client, operation_id, prompt=media.prompt(prompt) if media else prompt,
            images=images, model=vlm_model, **options,
        )

        receipt = usage.get("_vision_query_receipt") or {}
        sent_to = _accepted_by(receipt)
        if media is None:
            reply = _vlm_response(text, usage)
            pixels = _accepted_pixels(previous_attempt, receipt) if sent_to else frozenset()
            if source:
                return (_vision_file_reply(ctx, reply, sent_to, source=source, access="sample") if pixels
                        else f"No accepted delivery of this cut's pixels was confirmed.\n\n{reply}")
            if not pixels or not images or not images[0].get("input_path"):
                return reply
            source, access = _picture_evidence(ctx, images[0], pixels)
            return _vision_file_reply(ctx, reply, sent_to, source=source, access=access)
        if source:
            where = (f"{sent_to} received only the local cut '{media.path.name}'." if sent_to
                     else f"No accepted delivery of the local cut '{media.path.name}' was confirmed.")
            reply = f"{where}\n\n{text or '(no response from the model)'}"
        else:
            reply = media.reply(text, sent_to, basis if sent_to == vlm_model else
                                "the vision route the owner chose while this call waited")
        if not sent_to:  # no receipt names who took it: no delivery is claimed
            return reply
        return _vision_file_reply(ctx, reply, sent_to, source=source or {
            "source_path": str(media.path), "source_sha256": media.sha256}, access="sample" if source else "original")
    except Exception as e:
        from ouroboros.llm_claudexor import propagate_model_error
        if "operation_id" in locals():
            _vision_phase(ctx, operation_id, "failed")
        propagate_model_error(e)
        if isinstance(e, MediaRecipientChanged):
            return _refuse(ctx, f"⚠️ {e}", code="VLM_ERROR")
        for code in ("VLM_MEDIA_RECIPIENT_CHANGED", "VLM_NO_MEDIA_ROUTE"):  # raised before dispatch, in the child
            if media is not None and code in str(e):
                return _refuse(ctx, "⚠️ " + str(e)[str(e).index(code):], code="VLM_ERROR")
        log.warning("vlm_query failed: %s", e, exc_info=True)
        return _vlm_failure(ctx, "VLM_QUERY_FAILED", e, locals().get("vlm_model") or model, images)


def _emit_usage(ctx: ToolContext, usage: Dict[str, Any], model: str) -> None:
    """Emit LLM usage event for budget tracking."""
    if ctx.event_queue is None:
        return
    try:
        from ouroboros.event_usage import event_token_counts
        from ouroboros.utils import utc_now_iso as _now_iso

        event = {
            "type": "llm_usage",
            "model": (usage.get("model_role_route") or {}).get("model") or model,
            **event_token_counts(usage),  # #1578: unreported stays null, a reported 0 stays 0
            "usage": usage,
            **({"provider": str(usage["provider"])} if usage.get("provider") else {}),
            "cost": usage.get("cost"),
            "task_id": ctx.task_id,
            "ts": _now_iso(),  # when this call was accounted: the supervisor dates the task's progress by it
            "task_type": ctx.current_task_type or "task",
        }
        ctx.event_queue.put_nowait(event)
    except Exception:
        log.debug("Failed to emit VLM usage event", exc_info=True)


def attach_local_image_to_context(ctx: ToolContext, path: str, *, stamp: Any = None,
                                  observation: Optional[dict] = None, capture_source: str = "") -> Tuple[bool, str]:
    """Attach a LOCAL image file to the active conversation as a native image block.

    The single implementation behind BOTH the agent-called ``view_image`` tool and
    the host's same-round auto-attachment of tool-result images (results carrying
    ``auto_attach_image``, v6.81.1). One body on purpose: the two paths must never
    drift in trust boundary (allowed roots + protected-artifact policy + size cap +
    fail-closed MIME sniff via ``_load_local_image_payload``), durable-copy
    behavior (``uploads/views``) or message shape. Returns ``(ok, message)``;
    never raises.
    Blind/local routes need no guard: send-time routing captions/omits what they cannot see."""
    if not path:
        return False, _refuse(ctx, "⚠️ Provide a local image file path.")
    messages = getattr(ctx, "messages", None)
    if not isinstance(messages, list):
        return False, "⚠️ VIEW_IMAGE_UNAVAILABLE: no active conversation to attach the image to."
    payload, err = _load_local_image_payload(ctx, path, retain_original=True)
    if err:
        return False, err
    b64, mime = payload["base64"], payload["mime"]

    import pathlib

    src_name = pathlib.Path(path).name
    source_path = payload["source_path"]
    if observation is not None:
        observation.update(source_path=source_path, source_sha256=payload["source_sha256"])
    caption = f"[image: {src_name}; original: {source_path}" + (f"; {payload['note']}]" if payload.get("note") else "]")
    from ouroboros.context_images import admitted_path
    from ouroboros.loop import _append_or_merge_user_content

    admitted = admitted_path(messages, payload["input_path"])  # whose picture this copy is (``attachment_access``)
    _append_or_merge_user_content(messages, [
        {"type": "text", "text": caption},
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
            "_caption": caption,
            "_source_path": source_path,
            "_source_sha256": payload["source_sha256"],
            **({"_admitted_path": admitted} if admitted != source_path else {}),
            **({"_attachment_image": form} if (form := payload.get("_attachment_image")) else {}),
            **({"_capture_source": capture_source} if capture_source else {}),
        },
    ], stamp=stamp or ctx)  # a batch eviction of sent images names its origin on the live slot
    return True, (
        f"'{src_name}' is now attached as a local image block. Vision-capable remote routes can "
        f"inspect it inline; blind/local routes may receive a caption or placeholder at send time. "
        f"Original: {source_path}. {payload.get('note', '')} "
        f"It was read from local disk; this is NOT a web tool."
    )


@completed_local_read
def _view_image(ctx: ToolContext, path: str = "") -> str:
    """Bring a LOCAL image file into the active model's context NATIVELY.

    Resource class: local_file_to_model (NOT a web tool — it never touches the
    network, so it is available even under allowed_resources.web=false). For a
    vision-capable active remote route the image is injected as a native image
    content block (the agent sees it INLINE in its own reasoning, like a browser
    screenshot); send-time routing may caption/omit for blind/local routes. LOCAL PATHS ONLY
    (no URL / no base64), same trust boundary as read_file. Prefer this over
    vlm_query when you need to reason about the image yourself (charts, renders,
    screenshots, photos, scanned/printed text)."""
    observation = {}
    ok, message = attach_local_image_to_context(ctx, path, observation=observation)
    if ok:
        return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=message,
                                    meta={"image_attachment": {"status": "attached", **observation}}))
    return message


def get_tools() -> List[ToolEntry]:
    from ouroboros.tools.view_media import view_media_entry

    return [
        ToolEntry(
            name="analyze_screenshot",
            schema={
                "name": "analyze_screenshot",
                "description": (
                    "Ask a vision model, in a separate call, about this task's last browser screenshot. "
                    "Must call browse_page(output='screenshot') or browser_action(action='screenshot') first. "
                    "Returns a text description and analysis of the screenshot. "
                    "Use this to verify UI, check for visual errors, or understand page layout. "
                    "For MEDIA CONTENT (a video/image inside the page), prefer extract_video_frames + "
                    "view_image on the source file over screenshotting a compressed player rendering — "
                    "a clean frame beats a low-res player capture."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "What to look for or analyze in the screenshot (default: general description)",
                        },
                        "model": {
                            "type": "string",
                            "description": "VLM model to use. Empty uses the active/vision slot resolution (OUROBOROS_MODEL_VISION empty->Main, then light/main/fallback candidates).",
                        },
                    },
                    "required": [],
                },
            },
            handler=_analyze_screenshot,
            timeout_sec=2 * NESTED_SETTLEMENT_MARGIN_SEC,  # _vision_tool_timeout supplies the task window
        ),
        ToolEntry(
            name="vlm_query",
            schema={
                "name": "vlm_query",
                "description": (
                    "Ask a separate model about one local file_path (preferred), public image_url or image_base64. "
                    "Video, audio and PDF, including clips and subdocuments, go only to the owner's Vision model. "
                    "Local-only work cannot use shared cloud Vision, even by naming it. "
                    "Non-image files go unchanged. You get text only; use view_image to inspect pixels yourself."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "What to inspect in the file or image",
                        },
                        "file_path": {
                            "type": "string",
                            "description": "Workspace path or absolute readable path, e.g. a staged attachment, upload, skill screenshot or task artifact.",
                        },
                        "image_url": {
                            "type": "string",
                            "description": "Public URL of the image to analyze",
                        },
                        "image_base64": {
                            "type": "string",
                            "description": "Base64-encoded image data",
                        },
                        "image_mime": {
                            "type": "string",
                            "description": "MIME type for base64 image (default: image/png)",
                        },
                        "model": {
                            "type": "string",
                            "description": (
                                "Images, including extracted frames and pages: active/Vision, then Light/Main/fallback. "
                                "A name for video, audio or PDF must match the owner's Vision choice (Settings or wait)."),
                        },
                    },
                    "required": ["prompt"],
                },
            },
            handler=_vlm_query,
            timeout_sec=2 * NESTED_SETTLEMENT_MARGIN_SEC,  # _vision_tool_timeout supplies the task window
        ),
        ToolEntry(
            name="view_image",
            schema={
                "name": "view_image",
                "description": (
                    "Bring a LOCAL image natively into your context to SEE it yourself (vision-capable models). "
                    "Resource class: local_file_to_model — NOT a web tool; works even with web/network access "
                    "disabled. LOCAL PATHS ONLY (inside the task workspace, "
                    "uploads dir, or the task's artifact_store/task_drive — e.g. staged attachments under "
                    "artifact_store/attachments, or frames and page pictures from a local cut); no URLs. "
                    "Prefer this over vlm_query when you need "
                    "to reason about the image yourself rather than ask a separate model."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Local image path: relative to the active workspace, an exact staged attachments/<name>, or absolute where read_file reaches.",
                        },
                    },
                    "required": ["path"],
                },
            },
            handler=_view_image,
            timeout_sec=30,
        ),
        view_media_entry(),
    ]
