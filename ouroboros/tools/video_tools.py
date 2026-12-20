"""Auxiliary video operations: explicit route, exact owner decision and paid attempt custody."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ouroboros import usage_accounting as usage, usage_store
from ouroboros.artifacts import registered_task_artifact, store_task_artifact_bytes, stream_artifact_file, task_artifact_dir_path
from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch
from ouroboros.model_concurrency import limit_physical_send
from ouroboros.deadline_utils import deadline_clamped_timeout_sec
from ouroboros.gateways import video_api
from ouroboros.observability import persist_call, read_call_payload
from ouroboros.store import StoreError, read_file_bytes
from ouroboros.transport_custody import ProviderNotDispatched
from ouroboros.tools.media import _resolve_local_file
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import TOOL_CODE_SPECS, ToolResult, _publish_tool_result
from ouroboros.tools.vision_media import media_kind, media_route_key
from ouroboros.usage_ledger import is_abandoned_settlement
from ouroboros.video_routes import configured_video_routes, resolve_video_route, selected_video_route

_GENERATION = "video_generation"
_TERMINAL = frozenset({"completed", "failed", "cancelled", "expired"})
_MAX_PROMPT = 4000
_PAGE_SIZE = 20
_DECLINE = "Do not send"


def _budget_drive(ctx: ToolContext) -> Path:
    return Path(getattr(ctx, "budget_drive_root", None) or ctx.drive_root)


def _result(ctx, code, text, **facts):
    if facts:
        text += "\n" + json.dumps(facts, ensure_ascii=False)
    # Only the saved clip receipt attests a file. Analysis text can itself quote an artifact marker.
    meta = {"artifact_registered": bool(facts.get("video"))}
    if attempt := facts.get("request_id"):
        meta["video_attempt_id"] = attempt
    return _publish_tool_result(ctx, ToolResult(status=TOOL_CODE_SPECS[code].status, code=code, text=text, meta=meta))


def _list_video_models(ctx: ToolContext, operation: str) -> str:
    if operation not in {"read", "generate"}:
        return _result(ctx, "TOOL_ARG_ERROR", "operation must be read or generate.")
    rows = [{"model": route.model, "provider": route.capability.backend,
             "documentation": route.capability.documentation} for route in configured_video_routes(operation, _budget_drive(ctx), ctx=ctx)]
    return _result(ctx, "OK", "Connected options, from checked-in documentation only. No account was queried and no default was picked.",
                   operation=operation, models=rows)


def _operation_route(ctx, operation):
    route = selected_video_route(operation, _budget_drive(ctx), ctx=ctx)
    if route is None:
        return None, _result(ctx, "VIDEO_ROUTE_UNAVAILABLE", "Video is off or its selected route is unavailable. "
                             "Nothing was sent. Choose the corresponding model in Settings › Models.")
    return route, ""


def _prompt_valid(text):
    return isinstance(text, str) and bool(text.strip()) and len(text) <= _MAX_PROMPT


def _binding(route, category):
    # A revision can first become available after submission. Keep the actual credential/endpoint
    # witness independent of that stamp for GETs; still require any revision originally witnessed.
    recipient = media_route_key(route.model, dict(route.target, dispatch_account=''))
    if not recipient:
        raise ValueError('Missing video credential witness')
    return {"api_surface": category, "recipient": recipient, "model": route.model}


def _original_account(route, request):
    if route is None or not route.identity[3]:
        return False
    payer = request.get('identity')
    return (payer in (list(route.payer), [*route.payer[:3], ''])
            and _binding(route, _GENERATION)['recipient'] == request.get('recipient'))


def _submit(ctx, route, body, quiz_id, fingerprint, send):
    """One measured wire body. Keep private bytes separately from the redacted model-send record."""
    category = _GENERATION if route.capability.operation == 'generate' else 'video_analysis'
    candidate = _attempt_request(dict(route.target, usage_model=route.model), body, source="video_auxiliary")
    # Keep the upload witness in private custody. Chat's exact price binding must match a normal /generation receipt.
    video_binding = _binding(route, category)
    chat = route.capability.backend == 'openrouter' and route.capability.operation == 'read'
    request = replace(candidate, drive_root=_budget_drive(ctx), task_id=ctx.task_id, category=category,
        provider_receipt_binding=candidate.provider_receipt_binding if chat else video_binding,
        force_unknown_reservation=True, allow_live_fetch=False,
        provider_reported_cost_only=True, estimate_ordinary_pool=False, cost_evidence=None, prompt_count_basis="")
    attempt = None

    def prepare(reservation, **_):
        nonlocal attempt
        attempt = reservation.attempt_id
        _same_route(ctx, route, creating=True)
        _retain(ctx, attempt, route.model, "request", {"identity": list(route.payer), "recipient": video_binding['recipient'],
                                                       "policy": route.policy, "body": body})
        _claim_approval(ctx, quiz_id, fingerprint, attempt)

    def dispatch():
        # A free slot skips after_wait. The owner can still revoke the route during preparation.
        _same_route(ctx, route, creating=True)
        return send(attempt)

    try:
        response = usage.execute_physical_attempt(request,
            limit_physical_send(route.target, dispatch),
            before_dispatch=_candidate_before_dispatch(body, request, prepare=prepare),
            extractor=lambda value: _counters(route, value))
    except (ProviderNotDispatched, usage.PhysicalAttemptPreparationFailed, usage.PhysicalAttemptLimitExceeded, video_api.VideoAPIError) as exc:
        return None, _dispatch_error(ctx, exc, route, request_id=attempt or getattr(exc, 'attempt_id', None))
    return response, attempt


def _counters(route, envelope):
    if route.capability.backend == "openrouter" and route.capability.operation == "read":
        return usage.usage_from_response(envelope, provider="openrouter", provider_reported_cost_only=True)
    return _native_counters(route.target["provider"], envelope)


def _native_counters(provider, envelope):
    counters = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
    if provider == "openrouter":
        tokens = {key: counters[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if key in counters}
        cost = None if counters.get("is_byok") else usage.provider_cost_value(counters.get("cost"))
        return tokens, cost, cost is not None
    # Keep counters separate from charges. Omni video output has a distinct tariff and is not text completion.
    normalized = {name: counters[key] for name, key in (("prompt_tokens", "total_input_tokens"),
        ("completion_tokens", "total_output_tokens"), ("total_tokens", "total_tokens")) if key in counters}
    return normalized, None, False


def _same_route(ctx, old, *, creating=False):
    op, root = old.capability.operation, _budget_drive(ctx)
    current = selected_video_route(op, root, ctx=ctx) if creating else resolve_video_route(op, old.model, root, ctx=ctx)
    if (current is None or old.model != current.model or old.payer != current.payer
            or old.recipient != current.recipient or old.policy != current.policy):
        raise ProviderNotDispatched("The selected video connection or routing constraints changed before dispatch.")
    return current


def _dispatch_error(ctx, exc, route, *, request_id=None):
    if isinstance(exc, video_api.VideoAPIError):
        code, message = exc.code, str(exc)
    else:
        code, message = "VIDEO_NOT_DISPATCHED", "The selected video request could not be prepared for dispatch."
    if route.capability.operation == "read":
        message += " Analysis has no recovery job. Do not retry an uncertain upload."
    return _result(ctx, code, message, model=route.model, request_id=request_id, automatic_retry=False)


def _approval(ctx, route, question, *, file_name="", sha="", size=0):
    """Use the existing host decision ledger; user/model text and an attachment alone grant nothing."""
    from ouroboros.owner_quiz import VideoOffer, quiz_states
    from ouroboros.presence_owner_contact import contact_identity
    from ouroboros.tools.core_artifacts import _escalate, validate_quiz_payload

    if not route.identity[3] or not ctx.task_id:
        return "", _result(ctx, "VIDEO_RECIPIENT_UNPROVEN", "The account could not be bound to an approval. Nothing was sent.")
    operation = route.capability.operation
    proposal = json.dumps([operation, route.model, route.payer, route.recipient, route.policy, file_name, sha, question], sort_keys=True)
    token = "video-" + hashlib.sha256(proposal.encode()).hexdigest()
    recipient = _literal(route.model)
    if operation == "read":
        question_text = f"Send this MP4 ({size:,} bytes) to {recipient} for video analysis?"
        stake = ("This authorizes one analysis call. It sends the original video, including any sound, and the question "
                 f"below to the displayed API connection and may use its paid quota.\n\nFile: {_quoted(file_name)}"
                 f"\n\nSHA-256: {sha}\n\nQuestion: {_quoted(question)}")
        options = ["Send this video for analysis", _DECLINE]
    else:
        question_text = f"Generate one 8-second video on {recipient}?"
        stake = ("This authorizes a paid text-to-video request (720p, landscape). The API receives the prompt below."
                 f"\n\nPrompt: {_quoted(question)}")
        options = ["Generate this video", "Do not generate"]
    payload = validate_quiz_payload(question_text, options, stake, "", wait_for_answer=True)
    quiz_id, fingerprint = contact_identity(ctx.task_id, "quiz", {**payload, "wait_for_answer": True, "materials": []}, token)
    block = quiz_states(_budget_drive(ctx), ctx.task_id).get(quiz_id)
    if block is None:
        return "", _escalate(ctx, question=question_text, stake=stake, options=options, wait_for_answer=True,
                             request_id=token, _video_offer=VideoOffer(fingerprint))
    if (_accepted(block, fingerprint) and block.get("options") == options
            and block.get("question") == question_text and block.get("stake") == stake):
        return quiz_id, fingerprint
    return "", _result(ctx, "VIDEO_UPLOAD_NOT_APPROVED", "There is no unused, unrestricted approval for this exact video request and recipient. Nothing was sent.",
                       model=route.model)


def _accepted(block, fingerprint):
    return (block.get("video_offer") == block.get("request_fingerprint") == fingerprint and block.get("state") == "answered"
            and type(block.get("answered_index")) is int and block["answered_index"] == 0
            and not (block.get("answered_after_terminal") or block.get("comment") or block.get("video_attempt")))


def _claim_approval(ctx, quiz_id, fingerprint, attempt):
    from ouroboros.owner_quiz import _KEEP, _mutate_projection

    def claim(quizzes):
        block = quizzes.get(quiz_id) or {}
        if not _accepted(block, fingerprint):
            return _KEEP
        block["video_attempt"] = attempt

    rows = _mutate_projection(_budget_drive(ctx), ctx.task_id, claim)
    if rows.get(quiz_id, {}).get("video_attempt") != attempt:
        raise ProviderNotDispatched("The owner's approval was already used or changed; no new video request.")


def _quoted(text):
    # JSON preserves line breaks, repeated spaces and boundaries without closing the Markdown block.
    import re
    quoted = json.dumps(text, ensure_ascii=False)
    fence = '`' * max(3, 1 + max(map(len, re.findall(r'`+', quoted)), default=0))
    return f"\n\n{fence}json\n{quoted}\n{fence}"


def _literal(text):
    # Isolate a filename/model-supplied question from the host-authored consent wording and UI markup.
    import re
    return re.sub(r"([\\*_<>&`\[\]~!])", r"\\\1", " ".join(text.split()))


def _inspect_video(ctx: ToolContext, file_path: str, prompt: str) -> str:
    """Resolve the explicitly chosen route and ask before an original leaves."""
    if not _prompt_valid(prompt):
        return _result(ctx, "TOOL_ARG_ERROR", f"Supply a video question of 1–{_MAX_PROMPT} characters.")
    route, refusal = _operation_route(ctx, "read")
    if route is None:
        return refusal
    path, refusal = _resolve_local_file(ctx, file_path, max_bytes=video_api.MAX_INPUT_BYTES)
    if path is None:
        return _result(ctx, "PATH_BLOCKED" if "PATH_BLOCKED" in refusal else "VIDEO_INPUT_INVALID", refusal)
    try:
        data = read_file_bytes(path, limit=video_api.MAX_INPUT_BYTES + 1)
    except OSError:
        return _result(ctx, "VIDEO_INPUT_INVALID", "Could not read the file. Nothing was sent.")
    mime, kind = media_kind(data[:64], path.name)
    if len(data) > video_api.MAX_INPUT_BYTES or (mime, kind) != ("video/mp4", "video"):
        return _result(ctx, "VIDEO_INPUT_INVALID", "Supply a local MP4 within the upload limit. Nothing was sent.")
    digest = hashlib.sha256(data).hexdigest()
    quiz_id, fingerprint_or_result = _approval(ctx, route, prompt, file_name=str(path), sha=digest, size=len(data))
    if not quiz_id:
        return fingerprint_or_result

    body = video_api.analysis_body(route.target, route.capability.model, prompt, data, mime, route.policy)
    custody_errors = []

    def send(attempt):
        def received(response):
            try:
                _retain(ctx, attempt, route.model, "response", response)
            except (OSError, ValueError, StoreError) as exc:
                custody_errors.append(type(exc).__name__)  # keep the bill even on storage failure

        return video_api.read_video(route.target, body, timeout_sec=deadline_clamped_timeout_sec(ctx, 40), retain=received)

    response, request_id = _submit(ctx, route, body, quiz_id, fingerprint_or_result, send)
    if response is None:
        return request_id  # the refusal result
    answer = video_api.analysis_text(route.capability.backend, response)
    if not answer:
        return _result(ctx, "VIDEO_RESULT_INVALID", "No usable analysis was returned. No retry.", request_id=request_id,
                       response_custody_errors=custody_errors)
    return _result(ctx, "OK", answer, model=route.model, request_id=request_id, input_sha256=digest, input_bytes=len(data),
                   submitted="original MP4 and the question only", response_custody_errors=custody_errors)


def _call_id(attempt, stage):
    return f"{attempt}_video_{stage}"


def _retain(ctx, attempt, model, stage, payload):
    return persist_call(_budget_drive(ctx), task_id=ctx.task_id, call_id=_call_id(attempt, stage),
                        call_type=f"video_api_{stage}", payload=payload, keep_raw=True,
                        manifest={"invocation_id": attempt, "request_kind": "video", "model": model})


def _retained(ctx, attempt, stage, model):
    manifest, payload, _ref = read_call_payload(_budget_drive(ctx), task_id=ctx.task_id,
                                                call_id=_call_id(attempt, stage))
    if (manifest.get("invocation_id"), manifest.get("model")) != (attempt, model) or not isinstance(payload, dict):
        raise ValueError("Video call identity mismatch")
    return payload


def _observe_job(ctx, route, attempt, stage, custody_errors, send):
    """Keep the bounded original. A local write failure cannot erase a bill or authorize a retry."""
    def retain(key, body):
        try:
            _retain(ctx, attempt, route.model, key, body)
        except (OSError, ValueError, StoreError, RecursionError) as exc:
            custody_errors.append(f"{stage}: {type(exc).__name__}")

    try:
        job = send()
    except video_api.VideoAPIError as exc:
        if exc.body is not None:
            retain(f"{stage}_error_{uuid4().hex}", exc.body)
        raise
    # A nonterminal poll or an unusable locator is evidence, not the receipt recovery will consume.
    if ((stage == 'terminal' and job['status'] not in _TERMINAL)
            or (stage == 'media' and not (job.get('mp4') or job.get('content_url')))):
        stage = f"observation_{uuid4().hex}"
    retain(stage, job.source if isinstance(job, usage.ProviderJob.Projection) else job)
    return job


def _retained_job(ctx, attempt, stage, model, payer, known_id=None):
    """Reapply the wire validator, never trusting operational fields from a provider body."""
    backend = {"openrouter": "openrouter", "openai-compatible": "gemini"}[payer[0]]
    base = video_api.video_endpoint(backend, payer[2])
    if not base:
        raise ValueError('Invalid retained video endpoint')
    return video_api._job(backend, base, _retained(ctx, attempt, stage, model), known_id=known_id)


def _saved_clip(ctx, attempt, model, artifact, custody_errors):
    artifact = dict(artifact, absolute_path=str(task_artifact_dir_path(ctx.drive_root, ctx.task_id) / artifact["path"]))
    with usage_store.read(_budget_drive(ctx)) as txn:
        row = txn.attempt(attempt)
    note = " Receipt storage or settlement is incomplete. Do not generate again." if custody_errors else ""
    return _result(ctx, "OK", "Generated MP4 retained. Use send_video separately to deliver it." + note, model=model,
                   response_custody_errors=custody_errors,
                   request_id=attempt, video=artifact, actual_cost_usd=row.get("cost_usd"), cost_final=bool(row.get("cost_final")))


def _local_clip(ctx, attempt, model):
    try:
        artifact = _retained(ctx, attempt, "artifact", model)
    except FileNotFoundError:
        return None
    name = artifact["path"]
    if name != f"video-{artifact['sha256']}.mp4" or name != Path(name).name:
        raise ValueError("Invalid video artifact identity")
    record = registered_task_artifact(ctx.drive_root, ctx.task_id, name, strict=True)
    path = task_artifact_dir_path(ctx.drive_root, ctx.task_id) / name
    if not record or not record.get("immutable") or record.get("sha256") != artifact["sha256"] or not path.is_file():
        return None
    stream_artifact_file(path, expected=record)
    return artifact


def _media_receipt(ctx, route, attempt, terminal, custody_errors):
    try:
        media = _retained_job(ctx, attempt, "media", route.model, route.payer, terminal['id'])
    except FileNotFoundError:
        media = _observe_job(ctx, route, attempt, 'media', custody_errors,
            lambda: video_api.poll_video(route.target, terminal, timeout_sec=deadline_clamped_timeout_sec(ctx, 40)))
    if media["status"] != "completed" or media["id"] != terminal["id"]:
        raise ValueError("No completed media for this job")
    _, cost, final = _counters(route, media)
    if final and not _counters(route, terminal)[2]:
        # A later locator may include the first bill. Never replace a known terminal amount.
        with usage_store.read(_budget_drive(ctx)) as txn:
            row = txn.attempt(attempt)
        if row.get("cost_final"):
            return media
        binding = row.get("provider_receipt_binding")
        expected = _binding(route, _GENERATION)
        if (media["id"] != terminal["id"] or binding not in (expected, dict(expected, generation_id=media["id"]))):
            raise ValueError("Different video billing identity")
        # A concurrent reader cannot rewrite a reference already retained by the ledger.
        evidence = _retain(ctx, attempt, route.model, f"bill_{uuid4().hex}", {"id": media["id"], "usage": media["usage"]})
        receipt = usage.apply_provider_price_receipt(_budget_drive(ctx), attempt, {
            "attempt_id": attempt, "provider": route.target["provider"], "cost_usd": cost,
            "binding": binding, "evidence_ref": evidence["manifest_ref"]}, expected_revision=row["revision"])
        if receipt["status"] not in {"applied", "duplicate"}:
            raise ValueError("Video bill could not be reconciled")
    return media


def _generation_result(ctx, route, attempt, model, job, custody_errors):
    state = job["status"]
    if state != "completed":
        note = " The provider receipt could not be saved. Do not generate again." if custody_errors else ""
        return _result(ctx, "VIDEO_GENERATION_ENDED", f"The provider reported that the job ended: {state}." + note,
                       response_custody_errors=custody_errors,
                       request_id=attempt, model=model, job_state=state)
    try:
        route = _same_route(ctx, route)
        field = "mp4" if route.capability.backend == "gemini" else "content_url"
        if not job.get(field):
            job = _media_receipt(ctx, route, attempt, job, custody_errors)
        data = video_api.download_video(route.target, job, timeout_sec=deadline_clamped_timeout_sec(ctx, 40))
        name = f"video-{hashlib.sha256(data).hexdigest()}.mp4"
        artifact = store_task_artifact_bytes(ctx.drive_root, ctx.task_id, name, data, kind="generated_video")
    except (OSError, ValueError, StoreError, ProviderNotDispatched, video_api.VideoAPIError):
        note = "The provider receipt could not be saved. " if custody_errors else ""
        return _result(ctx, "VIDEO_ARTIFACT_UNAVAILABLE", "Generation completed but the video has not been retained. "
                       + note + "Use recover_video for the same attempt; do not generate it again.", request_id=attempt,
                       model=model, response_custody_errors=custody_errors)
    try:
        _retain(ctx, attempt, model, "artifact", artifact)
    except (OSError, ValueError, StoreError) as exc:
        custody_errors.append(f"artifact: {type(exc).__name__}")
    return _saved_clip(ctx, attempt, model, artifact, custody_errors)


def _generate_video(ctx: ToolContext, prompt: str) -> str:
    """One paid create; a queued job remains an open attempt until a terminal receipt."""
    if not _prompt_valid(prompt):
        return _result(ctx, "TOOL_ARG_ERROR", f"Supply a generation prompt of 1–{_MAX_PROMPT} characters.")
    route, refusal = _operation_route(ctx, "generate")
    if route is None:
        return refusal
    if not ctx.task_id:
        return _result(ctx, "VIDEO_TASK_REQUIRED", "Generation needs a task for paid-attempt custody; nothing was sent.")
    quiz_id, fingerprint_or_result = _approval(ctx, route, prompt)
    if not quiz_id:
        return fingerprint_or_result
    body = video_api.generation_body(route.target, route.capability.model, prompt, provider_policy=route.policy)
    custody_errors = []

    def send(request_id):
        job = _observe_job(ctx, route, request_id, 'submission', custody_errors,
            lambda: video_api.start_video(route.target, body, timeout_sec=deadline_clamped_timeout_sec(ctx, 120)))
        return usage.ProviderJob(job, status=job['status'])

    job, request_id = _submit(ctx, route, body, quiz_id, fingerprint_or_result, send)
    if job is None:
        return request_id
    if job["status"] not in _TERMINAL:
        if custody_errors:
            return _result(ctx, "VIDEO_OUTCOME_UNKNOWN", "The provider accepted the job but its receipt could not be saved. "
                           "Do not generate again.", response_custody_errors=custody_errors, request_id=request_id, model=route.model)
        return _result(ctx, "VIDEO_GENERATION_PENDING", "The provider accepted the job. Use recover_video; do not generate again.",
                       request_id=request_id, model=route.model)
    return _generation_result(ctx, route, request_id, route.model, job, custody_errors)


def _list_attempts(ctx, after):
    with usage_store.read(_budget_drive(ctx)) as txn:
        rows = txn.task_attempt_page(ctx.task_id, _GENERATION, after=after, limit=_PAGE_SIZE + 1)
    if rows is None:
        return _result(ctx, "TOOL_ARG_ERROR", "Use the cursor from this task's own attempt listing.")
    page = [{key: row.get(key) for key in ("attempt_id", "model", "state", "ts_last")} for row in rows[:_PAGE_SIZE]]
    return _result(ctx, "OK", "Video generation attempts only. An empty page does not rule out an in-flight call.",
                   attempts=page, next_after=page[-1]["attempt_id"] if len(rows) > _PAGE_SIZE else None)


def _settle_job(root, row, request, job):
    """Use the original attempt's payer and settlement policy, never today's account."""
    attempt, model, provider = row['attempt_id'], row['model'], row['provider']
    payer = request['identity']
    expected = {'api_surface': _GENERATION, 'recipient': request['recipient'], 'model': model}
    if (payer[0] != provider or row.get('provider_receipt_binding') not in (expected, dict(expected, generation_id=job['id']))):
        raise ValueError('Different video billing identity')
    reservation = usage.AttemptReservation(attempt, root, model, provider, row.get('reservation_upper_bound_usd'),
        connection=row.get('connection', ''), connection_revision=payer[3],
        provider_reported_cost_only=bool(row.get('provider_reported_cost_only')), manual_tariff=row.get('manual_tariff'))
    tokens, cost, final = _native_counters(provider, job)
    stored = usage.settle_attempt(reservation, tokens, cost_usd=cost, cost_final=final, expected_revision=row['revision'],
                                  job_status=job['status'], token_source=job)
    if stored['state'] != 'settled' or is_abandoned_settlement(stored) or stored.get('provider_job_status') != job['status']:
        raise ValueError('Terminal job settlement is not confirmed')


def _recover_video(ctx: ToolContext, request_id: str = "", after: str = "") -> str:
    """GET-only collection of an earlier attempt via the same connected account."""
    if not ctx.task_id:
        return _result(ctx, "VIDEO_TASK_REQUIRED", "Recovery needs the context of the task that sent the request.")
    if not request_id:
        return _list_attempts(ctx, after)
    if after:
        return _result(ctx, "TOOL_ARG_ERROR", "Use request_id or the listing cursor, not both.")
    root = _budget_drive(ctx)
    with usage_store.read(root) as txn:
        row = txn.attempt(request_id)
    if not row or row.get("task_id") != ctx.task_id or row.get("category") != _GENERATION:
        return _result(ctx, "TOOL_ARG_ERROR", "This request_id is not a video attempt of the current task.")
    if row["state"] == "released":
        return _result(ctx, "VIDEO_NOT_DISPATCHED", "This attempt was released without a billable dispatch.", request_id=request_id)
    model = row["model"]
    open_attempt = row['state'] in {'dispatched', 'unresolved'} or is_abandoned_settlement(row)
    custody_errors = []
    local = None
    try:
        local = _local_clip(ctx, request_id, model)
        if local and not open_attempt:
            return _saved_clip(ctx, request_id, model, local, custody_errors)
        request = _retained(ctx, request_id, "request", model)
        job = _retained_job(ctx, request_id, 'submission', model, request['identity'])
        if job["status"] not in _TERMINAL:
            try:
                job = _retained_job(ctx, request_id, 'terminal', model, request['identity'], job['id'])
            except FileNotFoundError:
                if local:
                    raise  # do not contact the provider to price an already collected clip
        if job['status'] in _TERMINAL:
            if open_attempt:
                _settle_job(root, row, request, job)
            if local:
                return _saved_clip(ctx, request_id, model, local, custody_errors)
            if job['status'] != 'completed':
                return _generation_result(ctx, None, request_id, model, job, custody_errors)
        # Only a missing terminal observation or missing media requires a connected account.
        route = resolve_video_route('generate', model, root, ctx=ctx)
        if not _original_account(route, request):
            return _result(ctx, 'VIDEO_RECIPIENT_UNPROVEN', 'The original account could not be rebound. No recovery request was sent.', request_id=request_id)
        if job['status'] not in _TERMINAL:
            route = _same_route(ctx, route)
            job = _observe_job(ctx, route, request_id, 'terminal', custody_errors,
                lambda: video_api.poll_video(route.target, job, timeout_sec=deadline_clamped_timeout_sec(ctx, 40)))
            if job['status'] not in _TERMINAL:
                return _result(ctx, 'VIDEO_GENERATION_PENDING', 'The original job is still pending.', request_id=request_id,
                               model=model, response_custody_errors=custody_errors)
            if open_attempt:
                _settle_job(root, row, request, job)
    except (OSError, ValueError, KeyError, StoreError, usage.UsageAccountingError, ProviderNotDispatched, video_api.VideoAPIError) as exc:
        if local:
            return _saved_clip(ctx, request_id, model, local, [f'accounting: {type(exc).__name__}'])
        return _result(ctx, "VIDEO_OUTCOME_UNKNOWN", "The result of the original request could not be observed yet. "
                       "Nothing was resubmitted.", request_id=request_id, model=model, response_custody_errors=custody_errors)
    return _generation_result(ctx, route, request_id, model, job, custody_errors)


def get_tools():
    def schema(name, description, properties, required):
        return {"name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required}}

    prompt = {"type": "string", "maxLength": _MAX_PROMPT}
    text = {"type": "string"}
    return [
        ToolEntry(name="list_video_models", handler=_list_video_models, is_code_tool=False, safety_policy="skip",
                  schema=schema("list_video_models", "Connected video options by operation; no probe or selection.",
                                {"operation": {"type": "string", "enum": ["read", "generate"]}}, ["operation"])),
        ToolEntry(name="inspect_video", handler=_inspect_video, is_code_tool=False, safety_policy="check",
                  schema=schema("inspect_video", "Requested MP4 analysis via Settings › Models. Repeat unchanged after owner approval to send the original and question; never retry an uncertain upload.",
                                {"file_path": text, "prompt": prompt}, ["file_path", "prompt"])),
        ToolEntry(name="generate_video", handler=_generate_video, is_code_tool=False, safety_policy="check",
                  schema=schema("generate_video", "Requested paid MP4 via Settings › Models. Repeat unchanged after approval; use recover_video on timeout or pending, send_video to deliver.",
                                {"prompt": prompt}, ["prompt"])),
        ToolEntry(name="recover_video", handler=_recover_video, is_code_tool=False, safety_policy="check",
                  schema=schema("recover_video", "List this task’s generation attempts or collect one by request_id. No resubmission.",
                                {"request_id": text, "after": text}, [])),
    ]
