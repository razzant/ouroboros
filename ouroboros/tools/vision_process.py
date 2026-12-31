"""VLM child IPC: typed custody crosses the existing tracked process boundary.

The parent owns waiting and cancellation. The child owns one LLM call and its
ordinary physical-attempt ledger; no wait controller or credentials cross IPC.
The call's rank in a local engine's queue does (``model_concurrency.owner_awaits``).
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional

from jsonschema import Draft202012Validator

from ouroboros import config
from ouroboros.observability import new_call_id
from ouroboros.usage_accounting import (
    PhysicalAttemptCapture, PhysicalAttemptContext, adopt_physical_attempt_capture,
    capture_attempt_ids, current_usage_scope, last_physical_attempt_capture, wait_cancellation_cause,
    wait_finalization_cause,
)
from ouroboros.utils import machine_json, read_text_across_replace, write_text_atomic

log = logging.getLogger(__name__)
_ADMIT_TIMEOUT_SEC = 15.0


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


_STRING = {"type": "string"}
_DICT = {"type": "object"}
_NULL_INT = {"type": ["integer", "null"]}
_CONTEXT = _object({
    "profile": {"enum": ["owner_max", "owner_low", "owner_nano", "task_local_low", "task_local_nano"]},
    "rendered_mode": {"enum": ["max", "low", "nano"]},
    "measurement_basis": {"enum": ["fresh_route_usage", "fresh_model_usage", "refused_input", "cold_estimate"]},
    "route_fp": _STRING, "round_id": _STRING,
    "target_total_tokens": _NULL_INT, "capacity_total_tokens": _NULL_INT,
    "context_target_miss": {"type": "boolean"}, "automatic_pass_used": {"type": "boolean"},
    "measurement_density": {"type": ["number", "null"]},
    "view_kind": _STRING,
    "response_reserve_tokens": {"type": "integer", "minimum": 0},
    "window_witness_bound": {"type": "boolean"},
    "window_observation_fp": _STRING,
    "required_book_tokens": {"type": "integer", "minimum": 0},
})
_CONTEXT["properties"].update(preferred_mode={"enum": ["", "max", "low", "nano"]}, mode_cause={  # optional: receipts
    "enum": ["", "memory", "request", "route", "window", "after_start"]},  # retained before these facts carry neither
    prefix={"type": ["object", "null"]},  # what the candidate did to its route's cached start (transcript_prefix)
    requested_load_window={"type": ["integer", "null"], "minimum": 0},
    target_input_tokens=_NULL_INT,
    no_memory_tokens=_NULL_INT)  # Low's missed target at the start: the request with no memory (memory_floor)
_CAPTURE = _object({
    **{key: _STRING for key in ("attempt_id", "model", "provider", "provider_code", "provider_error_type", "provider_error")},
    "state": {"enum": ["reserved", "released", "dispatched", "settled", "unresolved"]},
    "candidate_measurement_kind": {"enum": ["canonical_json_v1", "opaque"]},
    "max_completion_tokens": {"type": "integer", "minimum": 0},
    **{key: {"type": ["string", "null"]} for key in ("candidate_raw_sha256", "candidate_context_sha256")},
    **{key: _NULL_INT for key in ("candidate_raw_size_bytes", "candidate_context_size_bytes", "provider_status_code")},
    "candidate_manifest_ref": {"type": ["object", "null"]},
    "physical_context": {"anyOf": [_CONTEXT, {"type": "null"}]},
    "route_is_loopback": {"type": "boolean"},
    "processing_preference": _STRING,
    "submitted_processing_mode": _STRING,
    "processing_basis": {"type": ["object", "null"]},
    "effort": {"type": ["object", "null"]},
    "prompt_tokens_bounded_estimate": {"type": "integer", "minimum": 0},
    "provider_reported_cost_only": {"type": "boolean"},
})
_CAPTURE["properties"].update(  # Older receipts may omit these physical request facts.
    prompt_tokens_exact=_NULL_INT, context_window_tokens_exact=_NULL_INT, api_surface=_STRING,
    settled_price={"type": ["object", "null"]},
    density_scope={"type": ["string", "null"]}, connection_revision=_STRING,
)
# The wire digest alone identifies the images of older self-describing candidates.
_CAPTURE["properties"]["candidate_image_digests"] = {
    "type": ["array", "null"], "items": {"type": "string", "pattern": "^[0-9a-f]{64}$"}}
_CUSTODY = _object({
    "operation_id": _STRING, "invocation_id": {"type": "string", "minLength": 1},
    "request_ref": _DICT, "request_manifest_ref": _DICT,
})
_RECEIPT = _object({
    "receipt_id": {"type": "string", "minLength": 1},
    "custody": {"anyOf": [_CUSTODY, {"type": "null"}]},
    "capture": {"anyOf": [_CAPTURE, {"type": "null"}]},
})
_RESULT = _object({
    **_RECEIPT["properties"],
    "kind": {"enum": ["success", "model", "not_dispatched", "send_refused", "media_refused", "interrupted", "error"]},
    "text": _STRING, "usage": _DICT, "ledger_attempt_ids": {"type": "array", "items": _STRING},
    "error": _STRING, "problem": _DICT, "operation_id": _STRING,
    "model_role": _STRING, "route": _DICT, "unknown": {"type": "boolean"},
    "control_reason": _STRING, "model_result": {"type": ["object", "null"]},
})
_RESULT["properties"]["query"] = _DICT  # what a failed call carried (``LLMClient.vision_query``'s receipt), when it says


def _read_receipt(value: Any, receipt_id: str, *, terminal: bool = False) -> dict:
    Draft202012Validator(_RESULT if terminal else _RECEIPT).validate(value)
    if value["receipt_id"] != receipt_id:
        raise ValueError("VLM child receipt belongs to another invocation")
    capture, custody = value["capture"], value["custody"]
    if custody and capture and custody["invocation_id"] != capture["attempt_id"]:
        raise ValueError("VLM child operation and physical attempt disagree")
    if terminal and value["kind"] in {"model", "not_dispatched"}:
        problem = value["problem"]
        if not isinstance(problem.get("code"), str) or not problem["code"]:
            raise ValueError("VLM typed model error has no problem code")
        if not isinstance(problem.get("context", {}), dict):
            raise ValueError("VLM typed problem context must be an object")
        status = problem.get("context", {}).get("httpStatus", 0)
        if type(status) is not int:
            raise ValueError("VLM typed HTTP status must be an integer")
        if custody and custody["operation_id"] and custody["operation_id"] != value["operation_id"]:
            raise ValueError("VLM terminal error belongs to another model operation")
    # A child that lost its capture still names what it admitted, each before a create: the reservation its id
    # (``usage_accounting.reserve_attempt``), the operation its custody (``_ModelInvocation._receive``).
    if terminal and value["kind"] in {"not_dispatched", "send_refused"} and (value["unknown"] or (
            capture["state"] != "released" if capture else
            custody or value["operation_id"] or value["ledger_attempt_ids"])):
        raise ValueError("VLM non-dispatch requires its released physical attempt receipt, or no attempt at all")
    if terminal and value["kind"] == "send_refused" and value["control_reason"] != "deadline":
        raise ValueError("A refused VLM send names its own window")
    if terminal and value["kind"] == "media_refused" and (
            not value["error"] or value["unknown"] or custody or value["operation_id"] or value["control_reason"]
            or (capture is not None and capture["state"] != "released")
            or set(value["ledger_attempt_ids"]) - ({capture["attempt_id"]} if capture else set())):
        raise ValueError("An original's local refusal cannot have dispatched a model operation")
    return value


def _restore_capture(raw: dict | None) -> PhysicalAttemptCapture | None:
    if raw is None:
        return None
    values = dict(raw)
    if values.get("candidate_image_digests") is not None:
        values["candidate_image_digests"] = tuple(values["candidate_image_digests"])
    if values["physical_context"] is not None:
        values["physical_context"] = PhysicalAttemptContext(**values["physical_context"])
    return PhysicalAttemptCapture(**values)


def _capture_row(capture: Any) -> dict | None:
    """The physical attempt as IPC carries it, with the image digests only this process kept
    (``vision_routing.candidate_images``); a candidate nobody recorded stays unknown, never an empty set."""
    from ouroboros.vision_routing import candidate_images

    if not isinstance(capture, PhysicalAttemptCapture):
        return None
    digests = candidate_images(capture)
    # Only this private receipt carries the refused API connection back to the parent's wait.
    return {**asdict(capture), "candidate_image_digests": None if digests is None else sorted(digests),
            **({"connection_revision": capture.connection_revision} if capture.connection_revision else {})}


_BEFORE_PRIVATE_REPLACE: contextvars.ContextVar = contextvars.ContextVar("_vision_before_private_replace", default=None)


class _StaleAdmit(Exception):
    pass


def _atomic_write_private_json(path: Path, value: dict) -> None:
    before = _BEFORE_PRIVATE_REPLACE.get()
    chmod_done = False

    def _publish(replace, staged: Path, dest: Path) -> None:
        nonlocal chmod_done
        if not chmod_done and os.name != "nt":
            os.chmod(staged, 0o600)
            chmod_done = True
        if before is not None:
            before()
        replace(staged, dest)

    write_text_atomic(path, machine_json(value), publication=_publish)


atomic_write_json = _atomic_write_private_json


def _private_json(path: Path, value: dict) -> None:
    # Restrict permissions on the staged file before atomic publication so a chmod
    # failure can never leave an unpublished-to-parent file visible to the child.
    atomic_write_json(path, value)


class _Finalization(str):
    """Keep the transport's exact control string and carry its observation to the child's ledger."""
    control_cause: str


def child_main(payload_path: str) -> None:
    """Entrypoint imported by the tracked child, never a second wait owner."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched
    from ouroboros.llm_claudexor_inputs import child_account_admit_scope
    from ouroboros.model_concurrency import owner_action_calls
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.physical_attempt_context import observe_dispatch
    from ouroboros.tool_custody import vision_sender
    from ouroboros.tools.vision_media import MediaRecipientChanged
    from ouroboros.usage_accounting import UsageScope, usage_scope

    payload_file = Path(payload_path)
    kwargs = json.loads(payload_file.read_text(encoding="utf-8"))
    if kwargs.get("processing_connection"):
        kwargs["processing_connection"] = tuple(kwargs["processing_connection"])
    receipt_id = kwargs.pop("_receipt_id")
    raw_scope = kwargs.pop("_usage_scope", None)
    subscription = kwargs.pop("_subscription")
    account_admit = kwargs.pop("_account_admit", False) is True
    awaited = kwargs.pop("_owner_awaits", False) is True  # the parent's rank; none written queues as background
    # Existing timeout regression fixture; never a provider/auth bypass.
    sleep_for = float(kwargs.pop("_test_sleep_sec", 0) or 0)
    if sleep_for > 0:
        time.sleep(sleep_for)
    custody = receipted_custody = None
    custody_by_attempt: dict[str, dict] = {}
    admit_seq = [0]

    def checkpoint(capture):
        cap_custody = (custody_by_attempt.get(capture.attempt_id)
                       if isinstance(capture, PhysicalAttemptCapture) else custody)
        _private_json(payload_file.with_name("receipt.json"), {
            "receipt_id": receipt_id, "custody": cap_custody, "capture": _capture_row(capture),
        })

    def observe(value):
        nonlocal custody, receipted_custody
        # The transport also publishes activity. IPC keeps its custody-only ABI.
        projected = {key: value[key] for key in _CUSTODY["properties"] if key in value}
        Draft202012Validator(_CUSTODY).validate(projected)
        custody_by_attempt[projected["invocation_id"]] = projected
        if projected == receipted_custody:
            return
        custody = projected
        checkpoint(last_physical_attempt_capture())
        receipted_custody = custody  # A failed write stays eligible at the next observation.

    def control():
        try:
            value = json.loads(read_text_across_replace(payload_file.with_name("control.json")))
            if (not isinstance(value, dict) or value.get("receipt_id") != receipt_id
                    or not isinstance(value.get("reason"), str)):
                return "child_control_invalid"
            if value["reason"] == "finalize_requested" and set(value) == {"receipt_id", "reason", "control_cause"}:
                if not isinstance(value["control_cause"], str):
                    return "child_control_invalid"
                reason = _Finalization(value["reason"])
                reason.control_cause = value["control_cause"]
                return reason
            if set(value) != {"receipt_id", "reason"}:
                return "child_control_invalid"
            return value["reason"] or None
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError):
            return "child_control_unreadable"

    def admit_upload(target: dict, req_payload: dict, admit_role: str) -> None:
        admit_seq[0] += 1
        seq = admit_seq[0]
        asked = req_payload.get("account") or {}
        asked_pin = str(asked.get("profileId") or "") if asked.get("mode") == "pin" else ""
        try:
            _private_json(payload_file.with_name("admit_req.json"), {
                "receipt_id": receipt_id, "seq": seq,
                "model": str(target.get("usage_model") or ""), "account": asked_pin,
            })
        except OSError as exc:
            raise ClaudexorModelNotDispatched(
                {"code": "vision_admit_unavailable",
                 "message": f"VLM child account admission request could not be written ({type(exc).__name__})."},
                model_role=admit_role,
            ) from None
        deadline = time.monotonic() + float(_ADMIT_TIMEOUT_SEC)
        resp_path = payload_file.with_name("admit_resp.json")
        while time.monotonic() < deadline:
            if ctrl := control():
                raise ModelWaitInterrupted(str(ctrl), role=admit_role)
            try:
                resp = json.loads(read_text_across_replace(resp_path))
            except FileNotFoundError:
                resp = None
            except (OSError, ValueError, TypeError):
                resp = None
            if isinstance(resp, dict) and resp.get("receipt_id") == receipt_id and resp.get("seq") == seq:
                if resp.get("allow") is True:
                    return
                raise ModelWaitInterrupted(str(resp.get("reason") or "route_moved"), role=admit_role)
            time.sleep(0.005)
        raise ClaudexorModelNotDispatched(
            {"code": "vision_admit_unavailable",
             "message": "VLM parent account admission IPC timed out before upload."},
            model_role=admit_role,
        )

    if subscription:
        kwargs.update(model_poll_control=control, model_operation_observer=observe)
    envelope = {"receipt_id": receipt_id, "custody": None, "capture": None,
                "kind": "success", "text": "", "usage": {}, "ledger_attempt_ids": [],
                "error": "", "problem": {}, "operation_id": "", "model_role": "",
                "route": {}, "unknown": False, "control_reason": "", "model_result": None}
    restored = UsageScope(**raw_scope) if raw_scope is not None else None
    scope = usage_scope(restored) if restored is not None else contextlib.nullcontext()
    rank = owner_action_calls() if awaited else contextlib.nullcontext()
    admit_ctx = child_account_admit_scope(admit_upload) if (subscription and account_admit) else contextlib.nullcontext()
    # The API has no operation observer. Only a physical dispatch can identify what an interrupted child
    # was sending, including after a repair. No checkpoint is needed when the parent cannot interrupt it.
    observer = checkpoint if kwargs.pop("_watch_dispatch", False) else None
    with scope, rank, admit_ctx, capture_attempt_ids() as attempts, observe_dispatch(observer), vision_sender():
        try:
            envelope["text"], envelope["usage"] = LLMClient().vision_query(**kwargs)
        except BaseException as exc:
            envelope["kind"] = "error"
            envelope["error"] = f"{type(exc).__name__}: {exc}"
            envelope["query"] = getattr(exc, "vision_query_receipt", None) or {}
            if isinstance(exc, MediaRecipientChanged):
                envelope.update(kind="media_refused", error=str(exc))
            if subscription and isinstance(exc, PhysicalDispatchInterrupted):
                refused = getattr(exc, "physical_attempt_capture", None)
                if exc.control_reason != "deadline":  # a real control read here keeps its rail at the parent
                    exc = ModelWaitInterrupted(exc.control_reason, role=str(kwargs.get("model_role") or ""), cause=exc)
                elif refused is None or refused.state == "released":
                    # A child has no wait owner or tool window: this clock is only the window its parent selected
                    # (the task's own deadline arrives as a control). Unsent, with the capture it has, if any; the
                    # task's remaining time stays with its owner. An open attempt falls through to unknown.
                    envelope.update(kind="send_refused", control_reason=exc.control_reason)
            if isinstance(exc, (ClaudexorModelError, ModelWaitInterrupted)):
                cause = getattr(exc, "previous_error", None)
                cause = cause if isinstance(cause, ClaudexorModelError) else exc
                envelope.update(kind="interrupted" if isinstance(exc, ModelWaitInterrupted) else
                                "not_dispatched" if isinstance(exc, ClaudexorModelNotDispatched) else "model",
                                problem=getattr(cause, "problem", {}), operation_id=getattr(cause, "operation_id", ""),
                                model_role=exc.model_role, route=getattr(cause, "route", {}),
                                unknown=getattr(cause, "code", "") == "model_outcome_unknown",
                                control_reason=getattr(exc, "control_reason", ""),
                                usage=getattr(exc, "usage", {}), model_result=getattr(exc, "model_result", None))
            envelope["capture"] = _capture_row(getattr(exc, "physical_attempt_capture", None))
            envelope["ledger_attempt_ids"] = list(getattr(exc, "ledger_attempt_ids", []))
        else:
            envelope["capture"] = _capture_row(last_physical_attempt_capture())
        envelope["ledger_attempt_ids"] = list(dict.fromkeys([*attempts, *envelope["ledger_attempt_ids"]]))
    term_cap = envelope["capture"]
    envelope["custody"] = custody_by_attempt.get(term_cap["attempt_id"]) if isinstance(term_cap, dict) else custody
    # Stdout is the terminal channel of our own tracked child. A failed sidecar
    # write must not replace or discard an already paid model result.
    print(json.dumps(envelope), flush=True)


def _checkpoint(receipt_id: str, receipt_path: Path) -> dict:
    try:
        return _read_receipt(json.loads(receipt_path.read_text(encoding="utf-8")), receipt_id)
    except Exception as exc:
        # No checkpoint is no evidence of non-dispatch. Never invent an account,
        # provider receipt, operation id, or zero-cost physical capture.
        log.debug("VLM child checkpoint unavailable: %s", type(exc).__name__)
        return {}


def _record_interruption(scope, receipt: dict, cause: str) -> None:
    """Attach the parent's observation to the exact open attempt. Never settle it or wait for a writer."""
    from ouroboros import usage_store

    capture = receipt.get("capture") or {}
    if not scope or not scope.drive_root or capture.get("state") != "dispatched":
        return
    try:
        aid = capture["attempt_id"]
        with usage_store.hold(scope.drive_root, timeout_sec=0, migrate=False) as txn:
            row = txn.attempt(aid)
            if row and row["state"] == "dispatched" and row["task_id"] == scope.task_id:
                txn.record_evidence(aid, {"interruption_cause": cause}, expected_revision=row["revision"])
            txn.commit(wait_sec=0)
    except Exception as exc:
        log.warning("VLM child interruption could not be recorded: %s", type(exc).__name__)


def _unknown(receipt: dict, role: str, reason: str):
    from ouroboros.llm_claudexor import ClaudexorModelError

    custody = receipt.get("custody") or {}
    error = ClaudexorModelError({"code": "vlm_child_unsettled", "message": reason},
                               model_role=role, operation_id=custody.get("operation_id", ""), unknown=True)
    error.model_operation_custody = custody
    capture = _restore_capture(receipt.get("capture"))
    if capture is not None:
        error.physical_attempt_capture = capture
        error.ledger_attempt_ids = [capture.attempt_id]
        adopt_physical_attempt_capture(capture)
    return error


def _decode_terminal(value: dict, receipt_id: str) -> tuple[str, dict]:
    from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.tools.vision_media import MediaRecipientChanged

    data = _read_receipt(value, receipt_id, terminal=True)
    capture = _restore_capture(data["capture"])
    adopt_physical_attempt_capture(capture)
    if data["kind"] == "success":
        attempts = list(dict.fromkeys([
            *data["ledger_attempt_ids"], *data["usage"].get("ledger_attempt_ids", []),
        ]))
        if attempts or "ledger_attempt_ids" in data["usage"]:
            data["usage"]["ledger_attempt_ids"] = attempts
        return data["text"], data["usage"]
    if data["kind"] == "media_refused":
        error = MediaRecipientChanged(data["error"])
    elif data["kind"] in {"error", "send_refused"}:  # a tool failure; no task control a waiter could rewrap
        error = RuntimeError(data["error"])
    else:
        problem = data["problem"]
        cls = ClaudexorModelNotDispatched if data["kind"] == "not_dispatched" else ClaudexorModelError
        error = cls(problem, model_role=data["model_role"], operation_id=data["operation_id"],
                    route=data["route"], unknown=data["unknown"])
        # Restart is a cancellation to the task loop. Only the child's accounting needs the source.
        reason = "cancelled" if data["control_reason"] == "owner_restart" else data["control_reason"]
        if data["kind"] == "interrupted":
            error = ModelWaitInterrupted(reason, role=data["model_role"], cause=error)
            error.problem, error.operation_id, error.route = problem, data["operation_id"], data["route"]
        error.model_operation_custody = data["custody"]
        error.control_reason = reason
    if capture is not None:
        error.physical_attempt_capture = capture
    error.ledger_attempt_ids = data["ledger_attempt_ids"]
    error.usage = data["usage"]
    error.vision_query_receipt = data.get("query") or {}
    if data["model_result"] is not None:
        error.model_result = data["model_result"]
    raise error


def _parent_admit_account(role: str, model: str, orig_override: Any,
                          asked_pin: str | None) -> tuple[bool, str, BaseException | None]:
    """Revalidate a Settings-derived Vision child's account under parent authority."""
    from ouroboros.compatible_profiles import _HELPER_CALL_KEYS, drain_owed_custody
    from ouroboros.llm_route_options import send_account_pin
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE

    drain_owed_custody()
    tok = _HELPER_CALL_KEYS.set(None)
    try:
        pin = send_account_pin(role, model, orig_override)
    except ModelWaitInterrupted as err:
        return False, str(err.control_reason or ROUTE_MOVED_WAKE), err
    except Exception as err:
        if getattr(err, "_following_moved", False):
            return False, ROUTE_MOVED_WAKE, ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=err)
        return False, "connection_unavailable", err
    finally:
        _HELPER_CALL_KEYS.reset(tok)
    if asked_pin is not None and str(pin or "") != str(asked_pin or ""):
        err = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        from ouroboros.compatible_profiles import same_route_binding
        from ouroboros.llm_route_options import _helper_call_follows_settings
        from ouroboros.model_wait import current_model_wait
        from ouroboros.route_choice import _slot_role_binding

        if getattr(orig_override, "follow_settings", True) and _helper_call_follows_settings(current_model_wait(), role):
            cur = _slot_role_binding(role)
            if cur and same_route_binding(cur, (model, False, str(pin or ""))):
                err.helper_rebind = cur
        return False, ROUTE_MOVED_WAKE, err
    return True, "", None


def run_vision_child(*, child_timeout: Optional[float], subscription: bool,
                     child_end_ts: Optional[float] = None, **kwargs: Any) -> tuple[str, dict]:
    """One tracked child per attempt. With no task clock the wait can be open. Stop reaches a subscription
    through the operation watcher, an API call through the turn's tracked wait. Panic keeps the whole tree."""
    from ouroboros.compatible_profiles import _SettingsBindingPin, _override_matches, reject_incompatible_pin
    from ouroboros.deadline_utils import dispatch_window_remaining_sec
    from ouroboros.model_concurrency import owner_awaits
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.tools.shell import _tracked_subprocess_run
    from ouroboros.tools.shell_process import CommandStopped

    stop = kwargs.pop("stop", None)
    poll = kwargs.pop("model_poll_control", None)
    # A callback is process-local; the child's own observer writes typed IPC.
    kwargs.pop("model_operation_observer", None)
    role = str(kwargs.get("model_role") or "vision")
    orig_override = kwargs.get("model_account_override")
    waiter = current_model_wait()
    model_arg, local_arg = str(kwargs.get("model") or ""), bool(kwargs.get("use_local"))
    reject_incompatible_pin(model_arg, orig_override)
    check_implicit_api = (
        not subscription
        and isinstance(orig_override, _SettingsBindingPin)
        and getattr(orig_override, "follow_settings", True)
        and (waiter is None or not _override_matches(waiter, role, (model_arg, local_arg), orig_override))
    )

    def _check_implicit_api_slot() -> None:
        if not check_implicit_api:
            return
        from ouroboros.compatible_profiles import (
            _ignored_switch_stands, carried_ignored_slot, merge_exclusions, same_route_binding, slot_is_excluded,
        )
        from ouroboros.llm_route_options import _helper_call_follows_settings
        from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, live_route_scope

        with live_route_scope():
            if waiter is not None and not _helper_call_follows_settings(waiter, role):
                return
            current = _slot_role_binding(role)
            expected = orig_override.settings_binding or (model_arg, local_arg, str(orig_override))
            if current and not same_route_binding(current, expected):
                ctx_w = getattr(waiter, "tool_context", None) if waiter is not None else None
                all_ig = merge_exclusions(
                    getattr(orig_override, "ignored_slot", ()),
                    carried_ignored_slot(ctx_w, role, acting=False, reconcile=False) if ctx_w is not None else (),
                )
                if not (_ignored_switch_stands(role, all_ig) or slot_is_excluded(role, current, all_ig)):
                    err = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    err.helper_rebind = current
                    raise err

    admit_account = (
        subscription
        and waiter is not None
        and not _override_matches(waiter, role, (model_arg, local_arg), orig_override)
        and (orig_override is None or isinstance(orig_override, _SettingsBindingPin))
    )
    if admit_account:
        expected_pin = str(orig_override) if orig_override is not None else None
        ok, _why, pre_err = _parent_admit_account(role, model_arg, orig_override, expected_pin)
        if not ok and pre_err is not None:
            raise pre_err
    else:
        _check_implicit_api_slot()
    receipt_id = new_call_id("vision_child")
    # The child holds none of this context: its model call queues on a local engine with this call's rank.
    child_kwargs = {**kwargs, "model_account_override": None} if (
        not subscription and isinstance(orig_override, _SettingsBindingPin) and not str(orig_override)) else kwargs
    payload = {**child_kwargs, "_receipt_id": receipt_id, "_subscription": subscription, "_owner_awaits": owner_awaits()}
    if admit_account:
        payload["_account_admit"] = True
    scope = current_usage_scope()
    if scope is not None:
        payload["_usage_scope"] = {**vars(scope), "drive_root": str(scope.drive_root) if scope.drive_root else None}
        if not subscription and (stop is not None or child_timeout is not None):
            payload["_watch_dispatch"] = True
    stopped = threading.Event()
    admit_error: list[BaseException | None] = [None]
    admit_reason: list[str] = [""]
    with tempfile.TemporaryDirectory(prefix="ouro-vlm-") as directory:
        payload_path = Path(directory) / "payload.json"
        receipt_path = Path(directory) / "receipt.json"
        admit_req_path = Path(directory) / "admit_req.json"
        admit_resp_path = Path(directory) / "admit_resp.json"
        _private_json(payload_path, payload)

        def transport_control():
            last_admit_seq, next_poll_at, control_reason_sent = 0, 0.0, ""
            while not stopped.is_set():
                if admit_account:
                    try:
                        req = json.loads(read_text_across_replace(admit_req_path))
                    except FileNotFoundError:
                        req = None
                    except Exception:
                        req = None
                    if (isinstance(req, dict) and req.get("receipt_id") == receipt_id
                            and isinstance(req.get("seq"), int) and req["seq"] > last_admit_seq):
                        req_seq = req["seq"]
                        req_model = str(req.get("model") or model_arg)
                        req_account = str(req.get("account") or "")
                        ok, why, err = True, "", None
                        written, os_errors = False, 0

                        def _recheck_before_replace() -> None:
                            nonlocal ok, why, err
                            if control_reason_sent:
                                ok, why, err = False, control_reason_sent, None
                                raise _StaleAdmit()
                            cur_ok, cur_why, cur_err = _parent_admit_account(role, req_model, orig_override, req_account)
                            if not cur_ok:
                                ok, why, err = False, cur_why, cur_err
                                if cur_err is not None:
                                    admit_error[0], admit_reason[0] = cur_err, cur_why
                                raise _StaleAdmit()

                        while True:
                            if control_reason_sent:
                                ok, why, err = False, control_reason_sent, None
                            elif ok:
                                ok, why, err = _parent_admit_account(role, req_model, orig_override, req_account)
                                if not ok and err is not None:
                                    admit_error[0], admit_reason[0] = err, why
                            resp_body = {"receipt_id": receipt_id, "seq": req_seq, "allow": ok, "reason": why}
                            tok = _BEFORE_PRIVATE_REPLACE.set(_recheck_before_replace if ok else None)
                            try:
                                _private_json(admit_resp_path, resp_body)
                                written = True
                                break
                            except _StaleAdmit:
                                continue
                            except OSError as exc:
                                os_errors += 1
                                log.warning("VLM parent admit response write failed (attempt %d): %s", os_errors, type(exc).__name__)
                                if os_errors >= 5:
                                    break
                                if not stopped.is_set():
                                    stopped.wait(0.02)
                            finally:
                                _BEFORE_PRIVATE_REPLACE.reset(tok)
                        last_admit_seq = req_seq
                        if not written and admit_error[0] is None:
                            from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
                            admit_error[0] = ClaudexorModelNotDispatched(
                                {"code": "vision_admit_unavailable",
                                 "message": "VLM parent account admission response could not be written."},
                                model_role=role,
                            )
                            admit_reason[0] = "vision_admit_unavailable"
                now = time.monotonic()
                if poll is not None and not control_reason_sent and now >= next_poll_at:
                    try:
                        reason = poll()
                        if reason:
                            if reason == "cancelled" and wait_cancellation_cause(scope) == "app_restart":
                                reason = "owner_restart"
                            control = {"receipt_id": receipt_id, "reason": str(reason)}
                            if reason == "finalize_requested":
                                control["control_cause"] = wait_finalization_cause(scope)
                            _private_json(Path(directory) / "control.json", control)
                            control_reason_sent = str(reason)
                            if not admit_account:
                                return
                    except Exception as exc:
                        log.warning("VLM parent control unavailable: %s", type(exc).__name__)
                    next_poll_at = now + float(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC)
                stopped.wait(0.005 if admit_account else config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC)

        # The tracked runner's relative timeout may skip system sleep. Check the process wall end
        # (including settlement) in its existing wait slices, separately from a turn's actual Stop.
        expired = False

        def stop_or_expire():
            nonlocal expired
            if stop is not None and stop() is True:
                return True
            expired = dispatch_window_remaining_sec(deadline_ts=child_end_ts) == 0
            return expired

        watcher = None
        if subscription and (poll is not None or admit_account):
            context = contextvars.copy_context()
            watcher = threading.Thread(target=context.run, args=(transport_control,), daemon=True)
            watcher.start()
        try:
            if stop is not None and stop() is True:
                raise ModelWaitInterrupted("cancelled", role=role)
            executable = sys.executable or os.environ.get("OUROBOROS_AGENT_PYTHON") or "python3"
            # Check Fast against this boot. Only this launch gets the id, so Restart still starts a new generation.
            script = ("import sys; from ouroboros.process_custody import adopt_session_id; "
                      "adopt_session_id(sys.argv[1]); "
                      "from ouroboros.tools.vision_process import child_main; child_main(sys.argv[2])")
            command = [executable, "-c", script, current_custody_session_id(), str(payload_path)]
            if check_implicit_api:
                from ouroboros.route_choice import live_route_scope
                with live_route_scope():
                    _check_implicit_api_slot()
                    child_env = config.runtime_environ()
            else:
                child_env = config.runtime_environ()
            result = _tracked_subprocess_run(command,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                             text=True, timeout=child_timeout, stop=stop if child_end_ts is None else stop_or_expire,
                                             env=child_env)
            try:
                lines = [line for line in str(result.stdout or "").splitlines() if line.strip()]
                value = json.loads(lines[-1]) if lines else None
                _read_receipt(value, receipt_id, terminal=True)
            except Exception as exc:
                if subscription:
                    raise _unknown(_checkpoint(receipt_id, receipt_path), role, "VLM child returned no valid terminal receipt") from None
                raise RuntimeError("VLM child returned no valid terminal receipt") from exc
            capture_pre = _restore_capture(value["capture"])
            child_dispatched = (
                value["kind"] == "success"
                or bool(value.get("unknown"))
                or bool(value.get("operation_id"))
                or (capture_pre is not None and capture_pre.state != "released")
            )
            if (admit_error[0] is not None and not child_dispatched
                    and value["kind"] in {"interrupted", "not_dispatched"}
                    and not (value["kind"] == "interrupted" and value["control_reason"]
                             and value["control_reason"] != admit_reason[0])):
                err = admit_error[0]
                if capture_pre is not None:
                    err.physical_attempt_capture = capture_pre
                    adopt_physical_attempt_capture(capture_pre)
                err.ledger_attempt_ids = value["ledger_attempt_ids"]
                err.usage = value["usage"]
                err.vision_query_receipt = value.get("query") or {}
                err.model_operation_custody = value["custody"]
                raise err
            if subscription and value["kind"] == "error":
                error = _unknown(_checkpoint(receipt_id, receipt_path), role, value["error"] or "VLM child failed")
                capture = _restore_capture(value["capture"])
                if capture is not None:
                    error.physical_attempt_capture = capture
                    adopt_physical_attempt_capture(capture)
                error.ledger_attempt_ids = value["ledger_attempt_ids"]
                error.usage = value["usage"]
                error.vision_query_receipt = value.get("query") or {}
                raise error
            return _decode_terminal(value, receipt_id)
        except (CommandStopped, subprocess.TimeoutExpired) as exc:
            receipt = _checkpoint(receipt_id, receipt_path)
            cancelled = isinstance(exc, CommandStopped) and not expired
            _record_interruption(scope, receipt, wait_cancellation_cause(scope) if cancelled else "host_timeout")
            if cancelled:
                raise ModelWaitInterrupted("cancelled", role=role, cause=exc) from exc
            if subscription:
                raise _unknown(receipt, role, "VLM child exceeded its task execution window") from None
            raise TimeoutError(f"VLM query child did not settle within {child_timeout:g}s") from exc
        finally:
            stopped.set()
            if watcher is not None:
                watcher.join()
