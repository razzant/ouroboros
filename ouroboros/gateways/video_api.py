"""One text-to-video request at a time; the caller owns route, payer and job custody.

The native Gemini Interactions API and the public OpenRouter API are the only
supported transports. This port never submits again, follows redirects, or
sends a credential anywhere but its provider's configured official API root.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import time
from typing import Any, Callable, Iterator

import httpx

from ouroboros.deadline_utils import physical_dispatch_timeout
from ouroboros.net_transport import (
    env_proxies_configured, note_dropped_error, remote_httpx_transport, send_trace, verify_kwargs,
)
from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS
from ouroboros.transport_custody import ProviderNotDispatched

# Gateway processing bounds, not provider limits. A clip is kept up to the size send_video
# delivers (tools/core_artifacts._MAX_VIDEO_FILE_BYTES); inline base64 and its JSON add headroom.
MAX_VIDEO_BYTES = 50 * 1024 * 1024
_MAX_REQUEST_BYTES = 1024 * 1024  # text-only request bodies
_MAX_JSON_BYTES = 4 * 1024 * 1024
_MAX_ENCODED_VIDEO = 4 * ((MAX_VIDEO_BYTES + 2) // 3)
_MAX_MP4_BOXES = 16_384  # cap header work even when a short clip contains lots of small fragments
_READ_WAIT = 45.0  # one bounded exchange; a caller's timeout only shortens it
_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_OPENROUTER_BASES = {f"https://{region}openrouter.ai/api/v1" for region in ("", "eu.", "us.")}
_OR_CREATE_URLS = {f"{base}/videos" for base in _OPENROUTER_BASES}
_ATTRIBUTION_HEADERS = {key.lower(): key for key in OPENROUTER_APP_HEADERS}
_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,256}")
_SEGMENT = r"[A-Za-z0-9_-]+(?:[.:][A-Za-z0-9_-]+)*"
_API_PATH = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT})*(?:\?[A-Za-z0-9_.~=&,%:/-]{{1,512}})?")
_GEMINI_FILE = re.compile(rf"(?:{re.escape(_GEMINI_BASE)}/)?files/([A-Za-z0-9_-]{{1,256}})(?::download\?alt=media)?")
_RESOLUTION = re.compile(r"[1-9][0-9]{0,4}[pPkK]")  # the same shapes the route's catalog reader keeps
_ASPECT_RATIO = re.compile(r"[1-9][0-9]{0,3}:[1-9][0-9]{0,3}")
_BODY_KEYS = {
    "openrouter": {"model", "prompt", "duration", "resolution", "aspect_ratio", "generate_audio", "provider"},
    "gemini": {"model", "input", "store", "background", "stream", "response_format"},
}
_JOB_STATES = {"pending", "in_progress", "completed", "failed", "cancelled", "expired"}
_GEMINI_FAILURE_STATES = {"incomplete", "requires_action", "requires_continuation"}
_FILE_STATES = {"STATE_UNSPECIFIED", "PROCESSING", "ACTIVE", "FAILED"}
_OR_CREATE_REFUSALS = {400, 401, 402, 403, 404, 409, 413, 429}
_JOB_EVIDENCE = {"id", "job_id", "generation_id", "interaction_id", "polling_url", "unsigned_urls", "urls", "steps", "output_video"}
_OR_COUNTERS = {"prompt_tokens", "completion_tokens", "total_tokens"}
_GEMINI_COUNTERS = {
    "total_input_tokens", "total_output_tokens", "total_tokens", "total_thought_tokens",
    "total_tool_use_tokens", "total_cached_tokens",
}
_PRE_DISPATCH_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)

# Wire facts, read in the documentation on 2026-12-20 without a live call; recheck when a page changes.
# - OpenRouter, https://openrouter.ai/docs/api_reference/videos: POST /videos answers 202 {id, status,
#   polling_url}; GET that polling_url; a completed job lists unsigned_urls[0] = /videos/{id}/content?index=0,
#   while signed urls stay in the private reply. usage.cost may be null; is_byok marks a BYOK fee. The
#   documented POST /videos errors are 400, 401, 402, 403, 404, 409, 413 and 429.
# - Gemini, https://aistudio.google.com/docs/omni: an Interactions create with store true in the foreground,
#   response_format {type video, duration "3s"-"15s", resolution 360p/720p/1080p/4k, aspect_ratio 16:9 or
#   9:16, delivery uri}; no audio switch; the REST examples send no Api-Revision header. GET
#   /interactions/{id} returns the clip inline; a files/<id> output is read through the Files API once ACTIVE.
# - Gemini Files API, https://ai.google.dev/api/files (the known reference, not reread that day): File.state
#   is STATE_UNSPECIFIED, PROCESSING, ACTIVE or FAILED; sizeBytes is an int64 carried as a JSON string.
# The route chooses a take's values; this gateway checks their wire shape and keeps no model allowlist.


class VideoAPIError(RuntimeError):
    def __init__(self, code: str, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.body = None  # private error envelope for the shared physical-attempt reducer
        self.file_state = ""  # documented Files API state of a Gemini output that could not be read


class _VideoNotDispatched(VideoAPIError, ProviderNotDispatched):
    """No request left this port: a refusal before the socket, or a transport failure before dispatch."""


def openrouter_video_base(base_url: Any) -> str:
    """Return the exact documented API root for this video connection, or empty."""
    base = base_url.removesuffix("/") if isinstance(base_url, str) else ""
    return base if base in _OPENROUTER_BASES else ""


def video_endpoint(backend: str, raw_base: Any) -> str:
    from ouroboros.request_wire_google import google_chat_endpoint
    if backend == "gemini" and google_chat_endpoint(raw_base):
        return _GEMINI_BASE
    return openrouter_video_base(raw_base) if backend == "openrouter" else ""


def _wire_target(target: dict) -> tuple[str, str, dict[str, str]]:
    backend = target.get("video_backend")
    base = video_endpoint(backend, target.get("base_url"))
    key = target.get("api_key")
    if not isinstance(key, str) or not re.fullmatch(r"[!-~]{1,4096}", key):
        raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Video connection has no usable API credential.")
    # Match complete normalized spellings. Path/query/userinfo supplied by an
    # untrusted peer cannot participate in selecting where these headers go.
    if backend == "gemini" and base:
        return backend, _GEMINI_BASE, {"x-goog-api-key": key}
    if backend == "openrouter" and base:
        headers = {}
        for name, value in _object(target.get("default_headers")).items():
            canonical = _ATTRIBUTION_HEADERS.get(name.lower()) if isinstance(name, str) else None
            if canonical and isinstance(value, str) and re.fullmatch(r"[ -~]{1,2048}", value):
                headers[canonical] = value
        return backend, base, {**headers, "Authorization": f"Bearer {key}"}
    raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Video connection is not an official supported API endpoint.")


def openrouter_video_policy(policy: dict | None) -> dict:
    """Use only documented preferences expressible on the generation wire."""
    if not policy:
        return {}
    if not isinstance(policy, dict):
        raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "Invalid OpenRouter video provider policy.")
    if policy.get("zdr") is True:
        raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "OpenRouter video generation has no zero-data-retention endpoint.")
    if policy.get("allow_fallbacks") is False:
        raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "OpenRouter video generation cannot preserve the no-fallback policy.")
    # The guide and OpenAPI differ on allow_fallbacks and do not promise
    # pinned single-upstream semantics. Never drop a restrictive setting.
    supported = {"only", "order", "ignore", "data_collection"}
    result = {}
    for key, value in policy.items():
        if value is None or (key == "zdr" and value is False) or (key == "allow_fallbacks" and value is True):
            continue
        if key not in supported:
            raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "OpenRouter video generation cannot honor this provider policy.")
        if key == "data_collection":
            valid = value in ("allow", "deny")
        else:
            valid = isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)
            if key == "only":
                valid = valid and bool(value)
        if not valid:
            raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "Invalid or empty OpenRouter video provider selection.")
        result[key] = value
    return result


def _client(timeout: httpx.Timeout) -> httpx.Client:
    # Same TLS/keepalive/proxy substrate as the other first-party LLM adapters.
    options = verify_kwargs() if env_proxies_configured() else {"transport": remote_httpx_transport()}
    return httpx.Client(timeout=timeout, follow_redirects=False, **options)


def _official_url(url: Any, headers: dict) -> bool:
    """An official API URL of the provider whose credential, if any, the headers carry."""
    base = next((root for root in (_GEMINI_BASE, *_OPENROUTER_BASES)
                 if isinstance(url, str) and url.startswith(root + "/")), "")
    foreign = "authorization" if base == _GEMINI_BASE else "x-goog-api-key"
    return (bool(base) and bool(_API_PATH.fullmatch(url[len(base) + 1:]))
            and foreign not in {str(name).lower() for name in headers})


def _read_body(response: httpx.Response, limit: int, deadline: float) -> bytes:
    declared, length = response.headers.get("content-length", ""), None
    if declared.isascii() and declared.isdecimal():
        if len(declared) > 16 or (length := int(declared)) > limit:
            raise ValueError("Video provider response exceeded the size limit.")
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise ValueError("Video provider returned an unsupported content encoding.")
    if "transfer-encoding" in response.headers:
        length = None  # Transfer-Encoding takes precedence; only the stream can attest its end.
    if response.is_stream_consumed:
        data = response.content  # already buffered; reading it needs no socket wait
    else:
        chunks, buf = iter(response.iter_bytes()), bytearray()
        while length is None or len(buf) < length:
            # The deadline admits another read. It cannot erase a frame (including EOF) returned by one already in flight.
            if time.monotonic() >= deadline:
                raise TimeoutError("Video provider read deadline elapsed.")
            chunk = next(chunks, None)
            if chunk is None:
                break
            if len(buf) + len(chunk) > limit:
                raise ValueError("Video provider response exceeded the size limit.")
            buf.extend(chunk)
        data = bytes(buf)
    if len(data) > limit or (length is not None and len(data) != length):
        raise ValueError("Video provider response exceeded its size limit or did not match its declared length.")
    return data


def _attach_receipt(error: VideoAPIError, response: httpx.Response, method: str, url: str, deadline: float) -> None:
    """The complete bounded error reply for the attempt reducer, as a request-free witness, or nothing."""
    try:
        raw = _read_body(response, _MAX_JSON_BYTES, deadline)
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        note_dropped_error(exc)
        return  # HTTP status observed; no complete receipt
    kind = response.headers.get("content-type", "")
    # The live response carries the credential-bearing request and every provider header; the witness neither.
    error.response = error._witness = httpx.Response(
        error.status_code, content=raw, request=httpx.Request(method, url),
        headers={"Content-Type": kind} if kind.isascii() and 0 < len(kind) <= 256 else None)
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        parsed = None
    error.body = parsed if isinstance(parsed, dict) else None


def _video_job_evidence(payload: Any) -> bool:
    """Any sign of accepted work, on the envelope or its error, in either metadata carrier the reducer reads."""
    body = _object(payload)
    error = _object(body.get("error"))
    return "status" in body or any(
        _JOB_EVIDENCE & node.keys() or (isinstance(state := node.get("status"), str) and state in _JOB_STATES)
        for source in (body, error)
        for node in (source, *(_object(source.get(key)) for key in ("metadata", "openrouter_metadata"))))


def _failure_code(error: VideoAPIError, method: str, url: str, status: int) -> str:
    if not 400 <= status < 499 or status == 408:
        return "VIDEO_OUTCOME_UNKNOWN"
    if method == "POST":
        if url in _OR_CREATE_URLS:
            refused = openrouter_video_create_rejected(error, error.body)
        else:
            from ouroboros._usage_response import refusal_conflicts

            native_code = _object(_object(error.body).get("error")).get("code")
            refused = (type(native_code) is int and native_code == status and not _video_job_evidence(error.body)
                       and not refusal_conflicts(error, retained_payload=error.body))
        if not refused:
            return "VIDEO_OUTCOME_UNKNOWN"
    return "VIDEO_RATE_LIMITED" if status == 429 else "VIDEO_PROVIDER_REJECTED"


def _request(
    method: str, url: str, headers: dict, *, body: dict | None = None,
    limit: int = _MAX_JSON_BYTES, timeout_sec: float | None = None, timeout_max: float = _READ_WAIT, media: bool = False,
) -> tuple[int, bytes]:
    """One bounded exchange: the accepted HTTP status and the complete body."""
    if not isinstance(headers, dict) or method not in ("GET", "POST") or (body is None) != (method == "GET"):
        raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Video request shape is invalid.")
    if not _official_url(url, headers):
        raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Video request is not addressed to its provider's official API.")
    request_headers = {**headers, "Accept-Encoding": "identity"}
    content = None
    if body is not None:
        try:
            content = json.dumps(body, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, RecursionError):
            raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Video request payload could not be encoded.") from None
        if len(content) > _MAX_REQUEST_BYTES:
            raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Encoded video request exceeds the text-only request bound.")
        request_headers["Content-Type"] = "application/json"
    if timeout_sec is not None and (type(timeout_sec) not in (int, float) or not 0 < timeout_sec < math.inf):
        raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Video request timeout must be a positive finite number.")
    cap = min(timeout_max, timeout_sec) if timeout_sec is not None else timeout_max
    timeout = physical_dispatch_timeout(
        httpx.Timeout(cap, connect=min(10.0, cap), write=min(20.0, cap), pool=min(10.0, cap)))
    try:
        with _client(timeout) as client:
            # A GET's window opens here, before connecting: unchanged from before this gateway created jobs.
            deadline = time.monotonic() + timeout.read if method == "GET" else None
            with client.stream(method, url, headers=request_headers, content=content,
                               extensions=send_trace() if method == "POST" else {}) as response:
                if deadline is None:
                    # A POST's window opens only once its headers arrive: each read is bounded by the
                    # transport's own read timeout, but connecting, writing and waiting for headers cannot
                    # discard a complete created job that follows them.
                    deadline = time.monotonic() + timeout.read
                status = response.status_code
                if status not in ((200, 201, 202) if method == "POST" else (200,)):
                    error = VideoAPIError("VIDEO_OUTCOME_UNKNOWN", f"Video provider returned HTTP {status}.", status_code=status)
                    if not media and not 300 <= status < 400:
                        _attach_receipt(error, response, method, url, deadline)
                    error.code = _failure_code(error, method, url, status)
                    raise error
                if media and response.headers.get("content-type", "").split(";", 1)[0].strip().lower() not in {
                    "video/mp4", "application/octet-stream",
                }:
                    raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Video download did not return MP4 media.")
                return status, _read_body(response, limit, deadline)
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        note_dropped_error(exc)
        if isinstance(exc, _PRE_DISPATCH_ERRORS):
            raise _VideoNotDispatched("VIDEO_NOT_DISPATCHED", "Video request could not connect to the provider.") from None
        code = "VIDEO_DOWNLOAD_FAILED" if media else "VIDEO_OUTCOME_UNKNOWN"
        raise VideoAPIError(code, "Video provider response could not be read within its bounds.") from None


def _json_exchange(
    method: str, url: str, headers: dict, *, timeout_sec: float | None = None,
    body: dict | None = None, limit: int = _MAX_JSON_BYTES, timeout_max: float = _READ_WAIT,
) -> tuple[int, dict]:
    status, raw = _request(method, url, headers, body=body, limit=limit, timeout_sec=timeout_sec, timeout_max=timeout_max)
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Video provider did not return a JSON object.")
    return status, data


def request_json(
    method: str, url: str, headers: dict, *, timeout_sec: float | None = None,
    body: dict | None = None, limit: int = _MAX_JSON_BYTES, timeout_max: float = _READ_WAIT,
) -> dict:
    """One bounded JSON object from an official video API; empty headers make a public read."""
    return _json_exchange(method, url, headers, timeout_sec=timeout_sec, body=body, limit=limit,
                          timeout_max=timeout_max)[1]


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _rows(value: Any) -> list[dict]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _usage(body: dict, backend: str) -> dict:
    # Unknown provider fields stay in the private source, never in the operational projection.
    source = _object(body.get("usage"))
    fields = _OR_COUNTERS if backend == "openrouter" else _GEMINI_COUNTERS
    counters = {field: source[field] for field in fields
                if type(source.get(field)) is int and 0 <= source[field] < 2**53}
    if backend == "openrouter":
        cost = source.get("cost")
        if (type(cost) is int and 0 <= cost < 2**53) or (type(cost) is float and math.isfinite(cost) and cost >= 0):
            counters["cost"] = cost
        if "is_byok" in source:  # a present but malformed marker stays visible as None, never as retail
            counters["is_byok"] = source["is_byok"] if type(source["is_byok"]) is bool else None
    return counters


def _gemini_parts(body: dict, kind: str) -> list[dict]:
    return [part for step in _rows(body.get("steps")) if step.get("type") == "model_output"
            for part in _rows(step.get("content")) if part.get("type") == kind]


def _gemini_file(body: dict) -> str:
    """The one Files API name this interaction gives as its MP4 output; other URIs and stated types are ignored."""
    outputs = [*_gemini_parts(body, "video"), _object(body.get("output_video"))]
    names = {match[1] for part in outputs if part.get("mime_type", "video/mp4") == "video/mp4"
             and isinstance(ref := part.get("uri"), str) and (match := _GEMINI_FILE.fullmatch(ref))}
    return names.pop() if len(names) == 1 else ""


def _job_id(raw: Any) -> str:
    if not isinstance(raw, str) or not _JOB_ID.fullmatch(raw):
        raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Video provider job ID is missing or malformed.")
    return raw


def _accepted_without_status(body: dict, base: str, job_id: str) -> bool:
    """An OpenRouter HTTP 202 create that names its job and exact official locator and shows no other outcome."""
    return ("status" not in body and body.get("polling_url") == f"{base}/videos/{job_id}"
            and not {"error", "unsigned_urls", "urls"} & body.keys())


def _job(backend: str, base: str, body: dict, known_id: str | None = None, *, accepted_create: bool = False) -> dict:
    """Validated operational fields of one job reply; the reply itself stays private as ``.source``.

    ``accepted_create`` is true only for the HTTP 202 reply of a create. Such a reply that omits ``status`` is read
    as a pending acceptance, keeping the order recoverable; its cost and outcome stay as the private body shows them.
    """
    from ouroboros._usage_settlement import ProviderJob

    if not isinstance(body, dict):
        raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Video provider job reply is not an object.")
    try:
        job_id = _job_id(body.get("id"))
        if known_id is not None and job_id != known_id:
            raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Provider returned a different video job.")
        status = body.get("status")
        if accepted_create and backend == "openrouter" and _accepted_without_status(body, base, job_id):
            status = "pending"
        if isinstance(status, str) and backend == "gemini" and status in _GEMINI_FAILURE_STATES:
            status = "failed"
        if not isinstance(status, str) or status not in _JOB_STATES:
            raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Video provider returned an unrecognized job state.")
    except VideoAPIError as exc:
        exc.body = body
        raise
    job = ProviderJob.Projection(body, id=job_id, status=status, usage=_usage(body, backend))
    if backend == "openrouter":
        # A missing or foreign locator does not erase the observed job or its bill.
        locator = f"{base}/videos/{job_id}"
        if body.get("polling_url") == locator:
            job["polling_url"] = locator
        urls = body.get("unsigned_urls")
        if status == "completed" and isinstance(urls, list) and urls and urls[0] == f"{locator}/content?index=0":
            job["content_url"] = urls[0]
    elif status == "completed":
        for part in _gemini_parts(body, "video"):
            encoded = part.get("data")
            if part.get("mime_type") == "video/mp4" and isinstance(encoded, str) and 0 < len(encoded) <= _MAX_ENCODED_VIDEO:
                job["mp4"] = encoded
                break
        if file_id := _gemini_file(body):
            job["file_id"] = file_id
    return job


def generation_body(
    target: dict, model: str, prompt: str, *, duration: int, resolution: str, aspect_ratio: str,
    generate_audio: bool | None = None, provider_policy: dict | None = None,
) -> dict:
    """The exact, credential-free body of one text-to-video take, for custody and the single create."""
    backend, _, _ = _wire_target(target)
    if not (isinstance(model, str) and model.strip() and isinstance(prompt, str) and prompt.strip()
            and type(duration) is int and duration > 0
            and isinstance(resolution, str) and _RESOLUTION.fullmatch(resolution)
            and isinstance(aspect_ratio, str) and _ASPECT_RATIO.fullmatch(aspect_ratio)
            and (generate_audio is None or type(generate_audio) is bool)):
        raise VideoAPIError("VIDEO_INPUT_INVALID",
                            "Video model, prompt, duration, resolution, aspect ratio or audio setting is malformed.")
    if backend == "openrouter":
        payload = {"model": model, "prompt": prompt, "duration": duration,
                   "resolution": resolution, "aspect_ratio": aspect_ratio}
        if generate_audio is not None:
            payload["generate_audio"] = generate_audio
        if policy := openrouter_video_policy(provider_policy):
            payload["provider"] = policy
        return payload
    if provider_policy:
        raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "Direct Gemini cannot honor OpenRouter routing preferences.")
    if generate_audio is not None:
        raise VideoAPIError("VIDEO_INPUT_INVALID", "Direct Gemini video documents no audio setting; leave it unset.")
    # Stored, so a known ID stays retrievable on the same project after an interruption. A foreground
    # unary create: Omni is not documented as a background-execution model.
    return {"model": model, "input": prompt, "store": True, "background": False, "stream": False,
            "response_format": {"type": "video", "duration": f"{duration}s", "resolution": resolution,
                                "aspect_ratio": aspect_ratio, "delivery": "uri"}}


def start_video(target: dict, payload: dict, *, timeout_sec: float | None = None) -> dict:
    """The single create of one generation_body; its reply is the job receipt."""
    backend, base, headers = _wire_target(target)
    text = payload.get("prompt" if backend == "openrouter" else "input") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not set(payload) <= _BODY_KEYS[backend]:
        raise _VideoNotDispatched("VIDEO_INPUT_INVALID", "Only a text-to-video body from generation_body can be submitted.")
    if backend == "openrouter":
        http_status, reply = _json_exchange("POST", f"{base}/videos", headers, body=payload, timeout_sec=timeout_sec)
        return _job(backend, base, reply, accepted_create=http_status == 202)
    reply = request_json("POST", f"{base}/interactions", headers, body=payload,
                         limit=_MAX_ENCODED_VIDEO + _MAX_JSON_BYTES, timeout_sec=timeout_sec, timeout_max=595.0)
    return _job(backend, base, reply)


def openrouter_video_create_rejected(exc: BaseException, payload: Any) -> bool:
    """Wire facts only: this error's own complete receipt shows OpenRouter refusing the create without a job.

    A documented POST /videos error status, an integer ``error.code`` equal to it, a ``payload`` equal to
    ``exc.body`` and to the received bytes, and no evidence of work. What the refusal costs is the reducer's to decide.
    """
    from ouroboros._usage_response import refusal_conflicts

    witness = getattr(exc, "response", None)
    if (type(exc) is not VideoAPIError or witness is None or witness is not getattr(exc, "_witness", None)
            or exc.status_code not in _OR_CREATE_REFUSALS or witness.status_code != exc.status_code
            or witness.request.method != "POST"
            or str(witness.request.url) not in _OR_CREATE_URLS):
        return False
    try:
        received = json.loads(witness.content)
    except (ValueError, RecursionError):
        return False
    error = payload.get("error") if isinstance(payload, dict) else None
    return (isinstance(error, dict) and type(error.get("code")) is int and error["code"] == exc.status_code
            and payload == exc.body == received and not _video_job_evidence(payload)
            and not refusal_conflicts(exc, retained_payload=payload, for_zero=True))


def poll_video(target: dict, job: dict, *, timeout_sec: float | None = None) -> dict:
    """One GET of a known job at its validated locator; no new generation or implicit retry."""
    backend, base, headers = _wire_target(target)
    job_id = _job_id(job.get("id"))
    if backend == "gemini":
        reply = request_json("GET", f"{base}/interactions/{job_id}", headers,
                             limit=_MAX_ENCODED_VIDEO + _MAX_JSON_BYTES, timeout_sec=timeout_sec)
        return _job(backend, base, reply, known_id=job_id)
    locator = job.get("polling_url")
    if locator != f"{base}/videos/{job_id}":
        raise _VideoNotDispatched("VIDEO_OUTCOME_UNKNOWN", "This OpenRouter job has no validated polling URL. Nothing was requested.")
    observed = _job(backend, base, request_json("GET", locator, headers, timeout_sec=timeout_sec), known_id=job_id)
    observed.setdefault("polling_url", locator)  # a status reply may omit it; the submitted locator still names this job
    return observed


def _inline_mp4(encoded: Any) -> bytes:
    if not isinstance(encoded, str) or len(encoded) > _MAX_ENCODED_VIDEO:
        raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Gemini returned no bounded inline MP4 for this job.")
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Gemini returned malformed inline MP4 data.") from None


def _mp4_boxes(data: bytes, start: int, end: int, budget: Iterator[int]) -> Iterator[tuple[bytes, int, int]]:
    """Read ISO BMFF headers within one parent, skipping payloads without copying them."""
    while start < end:
        if next(budget, None) is None or end - start < 8:
            raise ValueError("Incomplete MP4 box or too many boxes.")
        kind, header = data[start + 4:start + 8], 8
        size = int.from_bytes(data[start:start + 4], "big")
        if size == 1:
            header = 16
            if end - start < header:
                raise ValueError("Incomplete extended MP4 box header.")
            size = int.from_bytes(data[start + 8:start + 16], "big")
        elif size == 0:
            size = len(data) - start  # extends to EOF, not just the end of an enclosing box
        if kind == b"uuid":
            header += 16
        if not header <= size <= end - start:
            raise ValueError("MP4 box extends beyond its enclosure or is smaller than its header.")
        yield kind, start + header, start + size
        start += size


def _mp4_video_track(data: bytes, start: int, end: int, budget: Iterator[int]) -> bool:
    """A video handler must belong to moov/trak/mdia, including the init movie of a fragmented MP4."""
    video = False
    for kind, track, track_end in _mp4_boxes(data, start, end, budget):
        if kind != b"trak":
            continue
        for kind, media, media_end in _mp4_boxes(data, track, track_end, budget):
            if kind != b"mdia":
                continue
            for kind, handler, handler_end in _mp4_boxes(data, media, media_end, budget):
                # hdlr FullBox: version/flags, pre-defined, handler type, then three reserved words.
                if kind == b"hdlr" and handler_end - handler >= 24 and data[handler + 8:handler + 12] == b"vide":
                    video = True
    return video


def _bounded_mp4(data: bytes) -> bool:
    """Require a file type, a video track and media; codec/sample decoding is left to the player."""
    if len(data) > MAX_VIDEO_BYTES:
        return False
    budget = iter(range(_MAX_MP4_BOXES))
    boxes = _mp4_boxes(data, 0, len(data), budget)
    try:
        kind, start, end = next(boxes, (b"", 0, 0))
        if kind != b"ftyp" or end - start < 8 or (end - start) % 4:
            return False
        video = media = False
        for kind, start, end in boxes:
            if kind == b"moov" and _mp4_video_track(data, start, end, budget):
                video = True
            elif kind == b"mdat" and end > start:
                media = True
        return video and media
    except ValueError:
        return False


def _gemini_file_bytes(base: str, headers: dict, file_id: str, timeout_sec: float | None,
                       before_content: Callable[[], bool] | None) -> bytes:
    """Read this interaction's named output at the fixed Files API origin, once it is ACTIVE, in one wait."""
    started = time.monotonic()
    meta = request_json("GET", f"{base}/files/{file_id}", headers, timeout_sec=timeout_sec)
    size, state = meta.get("sizeBytes"), meta.get("state")
    size = int(size) if isinstance(size, str) and size.isascii() and size.isdecimal() and len(size) <= 16 else size
    if (meta.get("name") != f"files/{file_id}" or state != "ACTIVE"
            or meta.get("mimeType", "video/mp4") != "video/mp4"
            or not (size is None or (type(size) is int and 0 < size <= MAX_VIDEO_BYTES))):
        error = VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Gemini output file is not an active MP4 within the clip bound.")
        named = meta.get("name") == f"files/{file_id}" and isinstance(state, str)
        error.file_state = state if named and state in _FILE_STATES else ""
        raise error
    # Metadata is a separate exchange: the connection can be revoked while we wait for it.
    if before_content is not None and not before_content():
        raise _VideoNotDispatched("VIDEO_DOWNLOAD_FAILED", "The wait ended after reading Gemini file metadata.")
    wait = (_READ_WAIT if timeout_sec is None else timeout_sec) - (time.monotonic() - started)
    if wait <= 0:
        raise _VideoNotDispatched("VIDEO_DOWNLOAD_FAILED", "The wait ended before the Gemini file was downloaded.")
    _, data = _request("GET", f"{base}/files/{file_id}:download?alt=media", headers,
                       limit=MAX_VIDEO_BYTES, media=True, timeout_sec=wait)
    if size is not None and len(data) != size:
        raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "The MP4 length differs from the Gemini file size.")
    return data


def download_video(target: dict, job: dict, *, timeout_sec: float | None = None,
                   before_content: Callable[[], bool] | None = None) -> bytes:
    """The bounded MP4 of a completed job, from that job's own validated output; never a new generation."""
    from ouroboros._usage_settlement import ProviderJob

    backend, base, headers = _wire_target(target)
    job_id = _job_id(job.get("id"))
    if job.get("status") != "completed":
        raise _VideoNotDispatched("VIDEO_DOWNLOAD_FAILED", "Video job has not completed. Nothing was requested.")
    if backend == "openrouter":
        url = job.get("content_url")
        if url != f"{base}/videos/{job_id}/content?index=0":
            raise _VideoNotDispatched("VIDEO_DOWNLOAD_FAILED", "OpenRouter returned no authenticated MP4 locator for this job.")
        _, data = _request("GET", url, headers, limit=MAX_VIDEO_BYTES, media=True, timeout_sec=timeout_sec)
    else:
        if isinstance(job, ProviderJob.Projection):
            job = _job(backend, base, job.source, known_id=job_id)  # locators only from this interaction's reply
        if job.get("mp4"):
            data = _inline_mp4(job["mp4"])
        elif isinstance(job, ProviderJob.Projection) and job.get("file_id"):
            data = _gemini_file_bytes(base, headers, job["file_id"], timeout_sec, before_content)
        else:
            raise _VideoNotDispatched("VIDEO_DOWNLOAD_FAILED", "Gemini returned no bounded MP4 for this interaction.")
    if not _bounded_mp4(data):
        raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Video output is not a bounded MP4 with a video track and media data.")
    return data
