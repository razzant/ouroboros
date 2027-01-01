"""Finish one-shot review registrations and bind session evidence to the observed run and durable start/capture."""

from __future__ import annotations

import pathlib
import re

# Other deltas (output parsing, context or a route-resolved model) are disclosures.
_OFF_ROUTE = "session_ran_off_pinned_route"
_WINDOW_REQUEST = re.compile(r"(?P<base>[^\s\[\]]+)\[1m\]")


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _created_by_panel(drive, row, seats) -> bool:
    """Whether this panel created ``row``'s registration: every creator custody names, by its run or by the start an
    owed duty keeps (all a refused creator leaves), is one of these seats. None named, or no recorded start: kept."""
    from ouroboros.delegate_custody_current import registration_snapshot
    from ouroboros.delegate_invocation import invocation_state
    from ouroboros.execution_domain import registration_engine

    named, _, duty = registration_snapshot(drive, row.project_id, row)
    creators = [run.invocation_id for run in named.values()
                if run.project_owned and registration_engine(run) == registration_engine(row)]
    if duty:
        creators.append(str(duty.get("invocation_id") or ""))
    own = {(row.task_id, seat["operation_id"], seat["seat_id"]) for seat in seats
           if seat.get("operation_id") and seat.get("seat_id")}
    starts = [invocation_state(drive, token) or {} for token in creators]
    return bool(starts) and all(
        (start.get("task_id"), start.get("operation_id"), start.get("slot_id")) in own for start in starts)


def retire_review_registrations(drive, record):
    """The wrapper has no periodic duty: before taking receipts, ask once more for each registration this panel created
    and an ended seat used, also while another seat keeps the wave open. The shared policy decides
    (``delegate_registration_policy.review_use``): a saved answer or a run its own store confirmed absent lets go, while
    an unsaved answer, an unknown start and every other reader still hold. No live-task census is known here, even on a
    reused drive."""
    from contextlib import closing
    import logging

    from ouroboros import delegate_custody as custody
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_invocation import operation_record, invocation_state
    from ouroboros.execution_domain import registration_engine, run_gateway
    from ouroboros.observability import read_call_manifest
    from ouroboros.review_seat_outcome import recover_review_source
    from ouroboros.tools.review_multi_model import review_request_task_id

    log = logging.getLogger(__name__)
    if not record or record.get("task_id"):
        return
    seats, ended = record.get("rows") or [], {}
    for seat in seats:
        try:
            operation, seat_id = str(seat.get("operation_id") or ""), str(seat.get("seat_id") or "")
            start = operation_record(drive, operation, seat_id) if operation and seat_id else None
            if start and start.get("state") == "failed_definite" and not start.get("run_id"):
                run_id = ((seat.get("outcome") or {}).get("usage_ref") or {}).get("delegated_run_id")
                bound = run(drive, run_id) if run_id else None
                token = bound.invocation_id if bound else ""
                if not run_id:
                    # The first refusal stays in the operation index. Before the ledger names the next run,
                    # only this seat's own producer can identify the retry. Its token is a lookup, not a release.
                    owner = review_request_task_id(None)
                    try:
                        manifest, _ = read_call_manifest(drive, task_id=owner, call_id=f"{operation}_error")
                    except FileNotFoundError:
                        continue
                    binding = _object(manifest.get("review_operation_binding"))
                    if (binding.get("task_id"), binding.get("slot_id"), binding.get("operation_id")) != (owner, seat_id, operation):
                        continue
                    token = str(binding.get("pending_invocation_id") or "")
                state = invocation_state(drive, token) if token else None
                start = {**state, "invocation_id": token} if state else None
            row = run(drive, start["run_id"]) if start and start.get("state") == "started" and start.get("run_id") else None
            if not (row and row.review_owned and row.settled
                    and row.task_id == review_request_task_id(None) and row.invocation_id
                    and row.invocation_id == start.get("invocation_id") and start.get("task_id") == row.task_id
                    and (start.get("operation_id"), start.get("slot_id")) == (operation, seat_id)
                    and (row.request_event.get("operation_id"), row.request_event.get("slot_id")) == (operation, seat_id)):
                continue
            absent = bool(row.closed_absent_store_id and row.closed_absent_store_id == row.daemon_store_id)
            if not absent and (record.get("state") != "settled"
                               or seat.get("operation_state") not in ("settled", "late_settled")):
                continue
            if not absent:
                try:
                    recover_review_source(drive, row)
                except OSError:
                    pass  # the locked release decision reports the still-owed read
            if row.project_id and not row.project_persistent and row.registration_outcome in ("", "kept"):
                ended[registration_engine(row), row.project_id] = row
        except Exception:
            log.warning("Review registration cleanup deferred", exc_info=True)
    for row in ended.values():  # one decision per registration, after every seat's own evidence is saved
        try:
            if _created_by_panel(drive, row, seats):
                with closing(run_gateway(row, read_owned_gateway)) as gateway:
                    if not custody.retire_project(drive, gateway, row):
                        log.warning("Review %s: its registration is still in use and was kept", row.run_id)
        except Exception:
            log.warning("Review registration cleanup deferred", exc_info=True)


def read_session_runs(drive_root: pathlib.Path) -> dict | None:
    """Read the isolated drive once; None is unreadable, not an empty drive."""
    from ouroboros.delegate_custody import custody_log_unreadable, replay

    try:
        return None if custody_log_unreadable(drive_root) else replay(drive_root)
    except (OSError, ValueError, RuntimeError):
        return None


def _same_path(left, right) -> bool:
    if not all(isinstance(path, (str, pathlib.Path)) and pathlib.Path(path).is_absolute() for path in (left, right)):
        return False
    a, b = (pathlib.Path(path).resolve(strict=False) for path in (left, right))
    if a == b:
        return True
    try:
        return a.samefile(b)  # case/firmlink aliases while a copy is live
    except FileNotFoundError:
        return False


def _invocation_for_run(drive, run) -> dict:
    from ouroboros.delegate_invocation import invocation_record

    recorded = invocation_record(drive, run.invocation_id)
    return {**recorded, "invocation_id": run.invocation_id} if recorded else {}


def _bound_start(drive, runs: dict, run, *, expected: dict, request: dict, row: dict, subject: dict) -> tuple[dict, str]:
    from ouroboros.delegate_invocation import LEGACY_GAP, operation_record
    from ouroboros.execution_domain import engine_key, is_remote_ref, recorded_ref
    from ouroboros.review_dispatch import invocation_mismatch
    from ouroboros.review_session_custody import recorded_review_shape, review_continuation_descends_from
    from ouroboros.subagents import parse_subagent_harness

    if not all(expected.values()) or request.get("task_id") != expected["task_id"]:
        return {}, "binding_absent"
    if run is None or not run.started_ts or run.task_id != expected["task_id"] or not run.invocation_id:
        return {}, "run_unbound"
    try:
        start = operation_record(drive, expected["operation_id"], expected["slot_id"], run_id=run.run_id) or {}
        if start.get("state") in (None, LEGACY_GAP):
            return {}, "start_unrecorded"
        if invocation_mismatch(start, expected, set()):
            return {}, "start_foreign"
        if start.get("state") == "failed_definite" and not start.get("run_id"):
            # The operation index names the first request. Only a proved non-start permits
            # looking past that row to the final run's own invocation or its legacy anchor.
            origin, seen = run, {run.run_id}
            while origin.continuation_of:
                origin = runs.get(origin.continuation_of)
                if not origin or origin.run_id in seen:
                    return {}, "start_unbound"
                seen.add(origin.run_id)
            start = _invocation_for_run(drive, origin)
            if start.get("run_id") != origin.run_id:
                return {}, "start_unbound"
            if invocation_mismatch(start, expected, set()):
                return {}, "start_foreign"
        if start.get("state") != "started" or run.root_task_id != start.get("root_task_id"):
            return {}, "start_unbound"
        if start.get("run_id") == run.run_id:
            if start.get("invocation_id") != run.invocation_id:
                return {}, "start_unbound"
        else:
            final = _invocation_for_run(drive, run)
            if (final.get("state"), final.get("run_id")) != ("started", run.run_id) or not (
                review_continuation_descends_from(drive, run.run_id, start)
            ):
                return {}, "start_unbound"
        route, body = row["route"], _object(start.get("request"))
        ref = recorded_ref(run)
        placement = str(ref.get("connection") or "") if is_remote_ref(ref) else ""
        if placement != (route.get("engine") or "") or engine_key(start) != engine_key(run):
            return {}, "engine_differs"
        if not body:
            return {}, "request_unrecorded"
        shape = recorded_review_shape(body)
        applied_shape = (run.access, run.mode, run.isolation, run.delegated)
        if body.get("_use_thread") is True or shape is None or applied_shape != (
            row.get("access") or "readonly", shape.mode, shape.isolation, shape.delegated
        ) or shape.access != run.access:
            return {}, "start_shape_differs"
        parsed = parse_subagent_harness(str(route.get("target_id") or ""))
        harness, model = getattr(parsed, "route_id", ""), getattr(parsed, "model", "") or ""
        if (body.get("harnesses") != [harness] or body.get("primaryHarness") != harness
                or start.get("route") != harness or run.route_id != harness or (body.get("model") or "") != model
                or (body.get("credentialProfileId") or "") != (route.get("profile_id") or "")):
            return {}, "start_route_differs"
        scope, root = _object(body.get("scope")), request.get("session_root")
        if scope.get("kind") != "project" or not _same_path(scope.get("root"), root):
            return {}, "target_differs"
        if subject and not _same_path(root, subject.get("checkout")):
            return {}, "target_differs"
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        return {}, f"start_unreadable:{type(exc).__name__}"
    return start, ""


def _checking_capture(drive, start: dict, run, *, request: dict, subject: dict, usage: dict) -> tuple[dict, str]:
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY
    from ouroboros.review_checking import read_one_shot_capture

    if start.get("authority_source") != INVESTIGATION_AUTHORITY or run.authority_source != INVESTIGATION_AUTHORITY:
        return {}, "checking_authority_unproven"
    area, target = start.get("execution_root"), request.get("session_root")
    if not _same_path(area, run.execution_root):
        return {}, "checking_copy_foreign"
    if not _same_path(_object(start["request"].get("execution")).get("workspaceRoot"), area):
        return {}, "request_root_differs"
    if not (_same_path(start.get("target_root"), target) and _same_path(run.target_root, target)):
        return {}, "target_differs"
    if _same_path(area, target) or _same_path(area, subject.get("root")):
        return {}, "checking_copy_is_target"
    source = _object(request.get("checking_source"))
    if subject and (source.get("kind"), source.get("parent"), source.get("tree")) != (
        "git_tree", subject.get("base"), subject.get("tree_sha")
    ):
        return {}, "checking_subject_differs"
    if subject and not _same_path(source.get("root"), subject.get("root")):
        return {}, "checking_source_root_differs"
    return read_one_shot_capture(
        drive, start["task_id"], start["operation_id"], source=source, execution_root=area,
        reported=_object(usage.get("checking_evidence")),
        legacy_run_id="" if run.run_id == start["run_id"] else run.run_id,
    )


def _processing_evidence(receipt: dict, start: dict, usage: dict) -> None:
    """Separate the captured request, the bound POST and the engine's final attempt.

    A missing START or a predecessor's body proves no option for this run. Only
    scalar tiers enter the packet. The payment evidence stays in custody.
    """
    from ouroboros.model_slots import CALL_TIERS

    run_id = usage.get("delegated_run_id")
    if not run_id or not start:
        return
    if start.get("run_id") == run_id:
        body = _object(start.get("request"))
        asked = _object(start.get("processing")).get("requested")
        if asked in ("", *CALL_TIERS):
            receipt["requested"] = {"processing_preference": asked}
            if "processingPreference" not in body:
                receipt["dispatched"]["processing_preference"] = None
        if (sent := body.get("processingPreference")) in CALL_TIERS:
            receipt["dispatched"]["processing_preference"] = sent

    # A legacy chain keeps each run's attempts in its own usage event.
    events = usage.get("session_usage_events")
    final = _object(events[-1]) if isinstance(events, list) and events else usage
    engine = _object(final.get("claudexor"))
    attempt = _object(usage.get("observed_attempt"))
    attempt_id = attempt.get("attempt_id")
    attempts = final.get("attempt_execution")
    if (not isinstance(attempt_id, str) or not attempt_id.strip() or not isinstance(attempts, list)
            or final.get("provider") != "claudexor" or engine.get("delegated_route") != attempt.get("harness_id")
            or final.get("delegated_run_id") != run_id or engine.get("run_id") != run_id
            or engine.get("observed_attempt") != attempt or final.get("observed_attempt") != attempt):
        return
    matching = [row for row in attempts if isinstance(row, dict) and row.get("attemptId") == attempt_id]
    if len(matching) != 1:
        return
    mode = _object(matching[0].get("processing")).get("observed")
    if mode in (*CALL_TIERS, "mixed"):
        receipt["observed"]["processing_preference"] = mode


def _window_witness(model: str, attempt: dict, harness: str, usage: dict, start: dict) -> bool:
    """The same run's final attempt asked for the literal requested window, not proof of its size."""
    from ouroboros.subscription_install_presets import HARNESS_CLAUDE

    engine, body = _object(usage.get("claudexor")), _object(start.get("request"))
    return (harness == HARNESS_CLAUDE and bool(start) and body.get("model") == model
            and attempt.get("requested_model") == model and bool(attempt.get("attempt_id"))
            and engine.get("run_id") == usage.get("delegated_run_id")
            and engine.get("observed_attempt") == attempt and engine.get("delegated_route") == harness
            and body.get("credentialProfileId") in (None, "", attempt.get("profile_id")))


def _model_evidence(parsed, receipt: dict, usage: dict, start: dict, name: str, mismatches: list[str]) -> None:
    from ouroboros.gateways.claudexor_identity import validated_catalog_match
    from ouroboros.provider_models import normalize_model_identity
    from ouroboros.route_spec import is_model_context_selector, is_model_family_selector

    harness, wanted = getattr(parsed, "route_id", ""), getattr(parsed, "model", "") or ""
    delegated = str(usage.get("delegated_route") or "")
    model = str(usage.get("resolved_model") or "")
    if not harness or delegated != harness:
        mismatches.append(f"harness_mismatch:{name}:{harness or 'invalid'}->{delegated or 'absent'}")
    attempt = _object(usage.get("observed_attempt"))
    coherent = all(attempt.get(key) == actual for key, actual in (
        ("model", model), ("harness_id", delegated), ("profile_id", usage.get("applied_profile")),
    ))
    catalog = validated_catalog_match(attempt.get("observed_model_catalog_match"), attempt) if coherent else None
    if catalog:
        receipt["observed"]["observed_model_catalog_match"] = catalog
    compared = catalog["id"] if catalog else model
    # A family's member, or the native id a context offer sent, stands for the request: the selector is never the label.
    kind, sent = ("family", "member") if is_model_family_selector(wanted) else ("context", "native")
    if kind == "family" or is_model_context_selector(harness, wanted):
        receipt[f"requested_{kind}"] = wanted
        member = str(attempt.get("submitted_model") or "") if coherent else ""
        asked = str(attempt.get("requested_model") or "") if coherent else ""
        if member:
            receipt[f"submitted_{sent}"] = member
        if asked and asked != wanted:
            receipt.update(attempt_requested_model=asked, model_verification=f"{kind}_request_differs")
            mismatches.append(f"model_mismatch:{name}:{wanted}->{asked}")
            return
        if not (asked and member):
            reason = f"{kind}_{sent}_incoherent" if not coherent else (
                f"{kind}_request_unrecorded" if not asked else f"{kind}_{sent}_unrecorded"
            )
            receipt["model_verification"] = reason if model else "absent"
            if model or reason == f"{kind}_request_unrecorded":
                mismatches.append(f"model_identity_unverified:{name}:{wanted}->{model or 'absent'}")
            return
        wanted = member
    if not wanted or not model:
        receipt["model_verification"] = "absent" if wanted else "route_resolved"
    elif (wanted == compared if catalog else normalize_model_identity(wanted) == normalize_model_identity(model)):
        receipt["model_verification"] = "catalog_match" if catalog else "exact"
    elif not catalog and any(char.isspace() for char in model):
        receipt["model_verification"] = "observed_display_label"
        mismatches.append(f"model_identity_unverified:{name}:{wanted}->{model}")
    elif (coherent and delegated == harness and (window := _WINDOW_REQUEST.fullmatch(wanted))
          and model == compared == window["base"] and _window_witness(wanted, attempt, harness, usage, start)
          and not any(delta.get("reason") == _OFF_ROUTE for delta in receipt["capability_delta"])):
        receipt["model_verification"] = "requested_window_unverified"
    else:
        receipt["model_verification"] = "mismatch"
        mismatches.append(f"model_mismatch:{name}:{wanted}->{compared}")


def bind_session_execution(drive, runs: dict | None, *, actor: dict, request: dict, usage: dict, transcript: str,
                           receipt: dict, subject: dict, owner: str, payer: str, mismatches: list[str]) -> None:
    """Add session-only evidence to one packet receipt without changing the panel's verdict."""
    from ouroboros.subagents import parse_subagent_harness

    row, observed = receipt["configured"], receipt["observed"]
    slot = receipt["slot_id"]
    name = f"{receipt['surface']}:{slot}"
    route = row["route"]
    run_id = observed["delegated_run_id"]
    run = (runs or {}).get(run_id)
    expected = {"task_id": owner, "surface": str(request.get("surface") or ""), "slot_id": slot,
                "operation_id": str(actor.get("operation_id") or "")}
    root = _object(request.get("reconciliation_identity")).get("root_task_id") or payer
    if root:
        expected["root_task_id"] = root
    access = row.get("access") or "readonly"
    applied = observed["access"]
    # Legacy read-only receipts carry no explicit access field. A writable seat and a
    # window-alias explanation both need the documented start of this execution.
    start, gap = ({}, "")
    if "access" in row or _WINDOW_REQUEST.search(str(route.get("target_id") or "")):
        start, gap = _bound_start(drive, runs or {}, run, expected=expected, request=request, row=row, subject=subject)
    _processing_evidence(receipt, start, usage)
    if runs is None:
        mismatches.append(f"session_custody_replay_unreadable:{name}")
    elif run is None:
        mismatches.append(f"session_custody_settlement_absent:{name}:{run_id or 'absent'}")
    settlement = None if run is None else {
        "settled": run.settled, "ledger_recorded": run.ledger_recorded, **run.registration_settlement(),
        "registration_discharged": not run.project_owned and not run.project_persistent,
        "bound_at": "panel_complete_custody_replay",
    }
    observed["settlement"] = settlement
    missing = [key for key in ("settled", "ledger_recorded", "registration_discharged")
               if (settlement or {}).get(key) is not True]
    if missing:
        mismatches.append(f"session_settlement_unproven:{name}:{','.join(missing)}")
    if observed["custody_durable"] is None and start and usage.get("collection") == "attach_only_observation":
        observed["custody_durable"] = True  # the cold producer did not claim this; the durable start and run do
    if observed["custody_durable"] is not True:
        mismatches.append(f"custody_unproven:{name}")
    if not run_id:
        mismatches.append(f"delegated_run_id_absent:{name}")
    if not (profile := observed["profile_id"]):
        mismatches.append(f"profile_absent:{name}")
    elif route.get("profile_id") and route["profile_id"] != profile:
        mismatches.append(f"profile_mismatch:{name}:{route['profile_id']}->{profile}")
    if applied != access:
        mismatches.append(f"readonly_access_unproven:{name}" if access == "readonly" else
                          f"access_mismatch:{name}:{access}->{applied or 'absent'}")
    elif "access" in row:
        capture = {}
        try:
            if not gap and (run.access_profile not in ("", access) or usage.get("requested_access", access) != access):
                gap = "start_shape_differs"
            if not gap and access != "readonly":
                capture, gap = _checking_capture(drive, start, run, request=request, subject=subject, usage=usage)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            gap = f"checking_evidence_unreadable:{type(exc).__name__}"
        if gap:
            kind = "session_binding" if access == "readonly" else "writable_access"
            mismatches.append(f"{kind}_unproven:{name}:{gap}")
        elif capture:
            receipt.update(access_verification="private_checking_copy", checking_capture=capture)
    if receipt["actor_status"] == "responded" and not transcript:
        mismatches.append(f"session_transcript_absent:{name}")
    if any(delta.get("reason") == _OFF_ROUTE for delta in receipt["capability_delta"]):
        mismatches.append(f"capability_delta:{name}:{_OFF_ROUTE}")
    _model_evidence(parse_subagent_harness(str(route.get("target_id") or "")), receipt, usage, start, name, mismatches)
