"""One video API request at a time; the caller owns route, payer and job custody.

The native Gemini Interactions API and public OpenRouter APIs are the only
supported transports here. This port never submits again, follows redirects,
or sends credentials to a provider-supplied origin.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import time
from typing import Any

import httpx

from ouroboros.deadline_utils import physical_dispatch_timeout
from ouroboros.net_transport import env_proxies_configured, remote_httpx_transport, verify_kwargs
from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS
from ouroboros.transport_custody import ProviderNotDispatched

# Conservative host limits, including headroom for base64 and JSON on the wire.
MAX_INPUT_BYTES = 14_000_000
MAX_VIDEO_BYTES = 32 * 1024 * 1024
_MAX_REQUEST_BYTES = 20_000_000
_MAX_JSON_BYTES = 4 * 1024 * 1024
_MAX_ENCODED_VIDEO = 4 * ((MAX_VIDEO_BYTES + 2) // 3)
_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_GEMINI_REVISION = "2026-05-20"
_OPENROUTER_BASES = {f"https://{region}openrouter.ai/api/v1" for region in ("", "eu.", "us.")}
_ATTRIBUTION_HEADERS = {key.lower(): key for key in OPENROUTER_APP_HEADERS}
_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,256}")
_CONTENT_QUERY = re.compile(r"\?index=(?:0|[1-9][0-9]{0,8})")
_JOB_STATES = {"pending", "in_progress", "completed", "failed", "cancelled", "expired"}
_GEMINI_FAILURE_STATES = {"incomplete", "requires_action", "requires_continuation"}
_OR_COUNTERS = {"prompt_tokens", "completion_tokens", "total_tokens"}
_GEMINI_COUNTERS = {
    "total_input_tokens", "total_output_tokens", "total_tokens", "total_thought_tokens",
    "total_tool_use_tokens", "total_cached_tokens",
}
_PRE_DISPATCH_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)


class VideoAPIError(RuntimeError):
    def __init__(self, code: str, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.body = None  # private error envelope for the shared physical-attempt reducer


class _VideoNotDispatched(VideoAPIError, ProviderNotDispatched):
    """The transport proved no request left; preserve this without a raw exception."""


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
        raise VideoAPIError("VIDEO_INPUT_INVALID", "Video connection has no usable API credential.")
    # Match complete normalized spellings. Path/query/userinfo supplied by an
    # untrusted peer cannot participate in selecting where these headers go.
    if backend == "gemini" and base:
        return backend, _GEMINI_BASE, {"x-goog-api-key": key, "Api-Revision": _GEMINI_REVISION}
    if backend == "openrouter" and base:
        headers = {}
        for name, value in _object(target.get("default_headers")).items():
            canonical = _ATTRIBUTION_HEADERS.get(name.lower()) if isinstance(name, str) else None
            if canonical and isinstance(value, str) and re.fullmatch(r"[ -~]{1,2048}", value):
                headers[canonical] = value
        return backend, base, {**headers, "Authorization": f"Bearer {key}"}
    raise VideoAPIError("VIDEO_INPUT_INVALID", "Video connection is not an official supported API endpoint.")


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


def _video_inputs(model: str, prompt: str) -> None:
    if not isinstance(model, str) or not model.strip() or not isinstance(prompt, str) or not prompt.strip():
        raise VideoAPIError("VIDEO_INPUT_INVALID", "Video model and prompt are required.")


def _client(timeout: httpx.Timeout) -> httpx.Client:
    # Same TLS/keepalive/proxy substrate as the other first-party LLM adapters.
    options = verify_kwargs() if env_proxies_configured() else {"transport": remote_httpx_transport()}
    return httpx.Client(timeout=timeout, follow_redirects=False, **options)


def _read_body(response: httpx.Response, limit: int, deadline: float) -> bytes:
    length = response.headers.get("content-length", "")
    if (length.isascii() and length.isdecimal()) and (len(length) > 16 or int(length) > limit):
        raise ValueError("Video provider response exceeded the size limit.")
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise ValueError("Video provider returned an unsupported content encoding.")
    data = bytearray()
    for chunk in response.iter_bytes():
        if time.monotonic() >= deadline:
            raise TimeoutError("Video provider read deadline elapsed.")
        if len(data) + len(chunk) > limit:
            raise ValueError("Video provider response exceeded the size limit.")
        data.extend(chunk)
    if time.monotonic() >= deadline:
        raise TimeoutError("Video provider read deadline elapsed.")
    return bytes(data)


def _request(
    method: str, url: str, headers: dict, *, body: dict | None = None,
    limit: int = _MAX_JSON_BYTES, timeout_sec: float | None = None, timeout_max: float = 45.0, media: bool = False,
) -> bytes:
    request_headers = {**headers, "Accept-Encoding": "identity"}
    content = None
    if body is not None:
        try:
            content = json.dumps(body, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, RecursionError):
            raise VideoAPIError("VIDEO_INPUT_INVALID", "Video request payload could not be encoded.") from None
        if len(content) > _MAX_REQUEST_BYTES:
            raise VideoAPIError("VIDEO_INPUT_INVALID", "Encoded video request exceeds the 20 MB wire limit.")
        request_headers["Content-Type"] = "application/json"
    if timeout_sec is not None and (type(timeout_sec) not in (int, float) or not 0 < timeout_sec < math.inf):
        raise VideoAPIError("VIDEO_INPUT_INVALID", "Video request timeout must be a positive finite number.")
    cap = min(timeout_max, timeout_sec) if timeout_sec is not None else timeout_max
    timeout = physical_dispatch_timeout(
        httpx.Timeout(cap, connect=min(10.0, cap), write=min(20.0, cap), pool=min(10.0, cap)))
    deadline = time.monotonic() + timeout.read
    try:
        with _client(timeout) as client:
            with client.stream(method, url, headers=request_headers, content=content) as response:
                status = response.status_code
                if status not in ((200, 201, 202) if method == "POST" else (200,)):
                    code = "VIDEO_OUTCOME_UNKNOWN"
                    if status == 429:
                        code = "VIDEO_RATE_LIMITED"
                    elif 400 <= status < 499:
                        code = "VIDEO_PROVIDER_REJECTED"
                    error = VideoAPIError(code, f"Video provider returned HTTP {status}.", status_code=status)
                    if not media:
                        error.response = response
                        try:
                            error.body = _object(json.loads(_read_body(response, _MAX_JSON_BYTES, deadline)))
                        except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
                            error.body = None  # HTTP status observed; no complete receipt
                    raise error
                if media and response.headers.get("content-type", "").split(";", 1)[0].strip().lower() not in {
                    "video/mp4", "application/octet-stream",
                }:
                    raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Video download did not return MP4 media.")
                return _read_body(response, limit, deadline)
    except _PRE_DISPATCH_ERRORS:
        raise _VideoNotDispatched("VIDEO_NOT_DISPATCHED", "Video request could not connect to the provider.") from None
    except (httpx.HTTPError, TimeoutError, ValueError):
        code = "VIDEO_DOWNLOAD_FAILED" if media else "VIDEO_OUTCOME_UNKNOWN"
        raise VideoAPIError(code, "Video provider response could not be read within its bounds.") from None


def request_json(method: str, url: str, headers: dict, **kwargs: Any) -> dict:
    """Decode the bounded JSON object from one authenticated provider request."""
    raw = _request(method, url, headers, **kwargs)
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Video provider did not return a JSON object.")
    return data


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
        if type(source.get("is_byok")) is bool:
            counters["is_byok"] = source["is_byok"]
    return counters


def _gemini_parts(body: dict, kind: str) -> list[dict]:
    return [part for step in _rows(body.get("steps")) if step.get("type") == "model_output"
            for part in _rows(step.get("content")) if part.get("type") == kind]


def analysis_body(target, model, prompt, data, mime, provider_policy=None):
    """The exact, credential-free request body for custody and the single POST."""
    backend, _, _ = _wire_target(target)
    _video_inputs(model, prompt)
    if mime != "video/mp4" or not isinstance(data, bytes) or len(data) > MAX_INPUT_BYTES or data[4:8] != b"ftyp":
        raise VideoAPIError("VIDEO_INPUT_INVALID", "Video understanding needs a valid MP4 of at most 14 MB.")
    encoded = base64.b64encode(data).decode("ascii")
    if backend == "openrouter":
        from ouroboros.llm import LLMClient

        content = [{"type": "text", "text": prompt},
                   {"type": "video_url", "video_url": {"url": f"data:{mime};base64,{encoded}"}}]
        return LLMClient.openrouter_unary_body(model, content, provider_policy)
    if provider_policy:
        raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "Direct Gemini cannot honor OpenRouter routing preferences.")
    inputs = [{"type": "video", "mime_type": mime, "data": encoded}, {"type": "text", "text": prompt}]
    return {"model": model, "input": inputs, "store": False, "stream": False}


def read_video(target, body, *, timeout_sec=None, retain=None):
    """Send the sealed body; leave completion and error evidence intact for accounting."""
    from ouroboros.llm import LLMClient

    backend, base, headers = _wire_target(target)
    try:
        response = LLMClient.send_sealed_unary(base, headers, body, protocol=backend,
                                             request_json=request_json, timeout_sec=timeout_sec)
    except VideoAPIError as exc:
        if retain and exc.body:
            retain(exc.body)
        raise
    if retain:
        retain(response)
    if backend == "gemini" and not analysis_text(backend, response):
        # A native interaction is not a Chat completion. Preserve its response for accounting.
        error = VideoAPIError("VIDEO_RESULT_INVALID", "No usable analysis was returned. No retry.")
        error.body = response
        error.response_body_error = True
        raise error
    return response


def analysis_text(backend, response):
    if backend == "openrouter":
        from ouroboros.llm import LLMClient

        return LLMClient.one_shot_chat_text(response)
    parts = _gemini_parts(response, "text") if response.get("status") == "completed" and not response.get("error") else []
    text = "\n".join(part["text"] for part in parts if isinstance(part.get("text"), str))
    return text if text.strip() else None


def _job_id(raw: Any) -> str:
    if not isinstance(raw, str) or not _JOB_ID.fullmatch(raw):
        raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Video provider job ID is missing or malformed.")
    return raw


def _openrouter_content(raw: Any, base: str, job_id: str) -> str:
    prefix = f"{base}/videos/{job_id}/content"
    return raw if isinstance(raw, str) and raw.startswith(prefix) and _CONTENT_QUERY.fullmatch(raw[len(prefix):]) else ""


def _job(backend: str, base: str, body: dict, known_id: str | None = None) -> dict:
    from ouroboros._usage_settlement import ProviderJob

    try:
        job_id = _job_id(body.get("id"))
        if known_id is not None and job_id != known_id:
            raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Provider returned a different video job.")
        status = body.get("status")
        if isinstance(status, str) and backend == "gemini" and status in _GEMINI_FAILURE_STATES:
            status = "failed"
        if not isinstance(status, str) or status not in _JOB_STATES:
            raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "Video provider returned an unrecognized job state.")
    except VideoAPIError as exc:
        exc.body = body
        raise
    job = ProviderJob.Projection(body, id=job_id, status=status, usage=_usage(body, backend))
    if backend == "openrouter":
        urls = body.get("unsigned_urls")
        if status == "completed" and isinstance(urls, list) and urls:
            # A missing/invalid download locator does not erase the observed job or bill.
            if locator := _openrouter_content(urls[0], base, job_id):
                job["content_url"] = locator
    elif status == "completed":
        for part in _gemini_parts(body, "video"):
            encoded = part.get("data")
            if part.get("mime_type") == "video/mp4" and isinstance(encoded, str) and 0 < len(encoded) <= _MAX_ENCODED_VIDEO:
                job["mp4"] = encoded
                break
    return job


def generation_body(target: dict, model: str, prompt: str, *, provider_policy: dict | None = None) -> dict:
    """Prepare one text-to-video submission (8 seconds, 720p, landscape)."""
    backend, _, _ = _wire_target(target)
    _video_inputs(model, prompt)
    if backend == "openrouter":
        policy = openrouter_video_policy(provider_policy)
        payload = {"model": model, "prompt": prompt, "duration": 8, "resolution": "720p", "aspect_ratio": "16:9"}
        if policy:
            payload["provider"] = policy
        return payload
    else:
        if provider_policy:
            raise VideoAPIError("VIDEO_POLICY_UNSUPPORTED", "Direct Gemini cannot honor OpenRouter routing preferences.")
        # Store only generation, so a known ID remains retrievable on the same
        # project after an interruption. This is a foreground unary create;
        # Omni is not documented as a background-execution model.
        return {"model": model, "input": prompt, "store": True, "background": False, "stream": False,
                "response_format": {"type": "video", "duration": "8s", "resolution": "720p",
                                    "aspect_ratio": "16:9", "delivery": "uri"}}


def start_video(target: dict, payload: dict, *, timeout_sec: float | None = None) -> dict:
    backend, base, headers = _wire_target(target)
    if backend == "openrouter":
        response = request_json("POST", f"{base}/videos", headers, body=payload, timeout_sec=timeout_sec)
    else:
        response = request_json("POST", f"{base}/interactions", headers, body=payload,
                                limit=_MAX_ENCODED_VIDEO + _MAX_JSON_BYTES, timeout_sec=timeout_sec, timeout_max=180.0)
    return _job(backend, base, response)


def poll_video(target: dict, job: dict, *, timeout_sec: float | None = None) -> dict:
    """One GET by previously observed job ID; no new generation or implicit retry."""
    backend, base, headers = _wire_target(target)
    job_id = _job_id(job.get("id"))
    if backend == "openrouter":
        response = request_json("GET", f"{base}/videos/{job_id}", headers, timeout_sec=timeout_sec)
    else:
        response = request_json("GET", f"{base}/interactions/{job_id}", headers,
                                limit=_MAX_ENCODED_VIDEO + _MAX_JSON_BYTES, timeout_sec=timeout_sec)
    return _job(backend, base, response, known_id=job_id)


def download_video(target: dict, job: dict, *, timeout_sec: float | None = None) -> bytes:
    """Return the bounded MP4 of a completed job, without starting generation."""
    backend, base, headers = _wire_target(target)
    job_id = _job_id(job.get("id"))
    if job.get("status") != "completed":
        raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Video job has not completed.")
    if backend == "gemini":
        encoded = job.get("mp4")
        if not isinstance(encoded, str) or not encoded or len(encoded) > _MAX_ENCODED_VIDEO:
            raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Gemini returned no bounded inline MP4 for this job.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Gemini returned malformed inline MP4 data.") from None
    else:
        if not (url := _openrouter_content(job.get("content_url"), base, job_id)):
            raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "OpenRouter returned no authenticated MP4 locator for this job.")
        data = _request("GET", url, headers, limit=MAX_VIDEO_BYTES, media=True, timeout_sec=timeout_sec)
    if len(data) > MAX_VIDEO_BYTES or data[4:8] != b"ftyp":
        raise VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Video output is not a bounded MP4.")
    return data
