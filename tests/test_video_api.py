"""Fixture-based text-to-video request, reply and custody tests; no provider credentials or sockets."""

import base64
import json
import traceback
from types import SimpleNamespace

import httpx
import pytest

from ouroboros.gateways import video_api as api
from ouroboros.transport_custody import ProviderNotDispatched, is_pre_dispatch_transport_failure
from tests._video_fixture import MP4

OR_BASE = "https://eu.openrouter.ai/api/v1"
GOOGLE_BASE = "https://generativelanguage.googleapis.com/v1beta"
OR = {"video_backend": "openrouter", "base_url": OR_BASE + "/", "api_key": "fixture-key",
      "default_headers": {"http-referer": "https://example.test/", "X-OpenRouter-Title": "Fixture",
                          "authorization": "wrong", "cookie": "wrong"}}
GEMINI = {"video_backend": "gemini", "base_url": GOOGLE_BASE + "/openai/", "api_key": "fixture-google",
          "default_headers": {"authorization": "wrong", "cookie": "wrong"}}
ENCODED = base64.b64encode(MP4).decode()
FTYP = bytes.fromhex("000000186674797069736f6d0000000069736f6d69736f32")
# Identities outside any documented list: the gateway keeps no model allowlist.
OR_MODEL = "fixture-lab/text-video-1"
G_MODEL = "fixture-gemini-video"
TAKE = {"duration": 8, "resolution": "720p", "aspect_ratio": "16:9"}
POLL = OR_BASE + "/videos/job_001"
CONTENT = POLL + "/content?index=0"
FILE = GOOGLE_BASE + "/files/clip-7"


def _wire(monkeypatch, replies):
    seen = []
    timeouts = []
    iterator = iter(replies)

    def handler(request):
        seen.append(request)
        reply = next(iterator)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def connect(timeout):
        timeouts.append(timeout)
        return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False, timeout=timeout)

    monkeypatch.setattr(api, "_client", connect)
    return seen, timeouts


def _clip(data=MP4):
    return httpx.Response(200, content=data, headers={"Content-Type": "video/mp4"})


def _submit(target, model, prompt="A garden", **kwargs):
    return api.start_video(target, api.generation_body(target, model, prompt, **{**TAKE, **kwargs}))


def test_openrouter_submit_poll_and_download_same_regional_job(monkeypatch):
    submitted = {"id": "job_001", "polling_url": POLL, "status": "pending"}
    # This status reply omits polling_url: the locator validated at submission still names the job.
    done = {"id": "job_001", "status": "completed", "unsigned_urls": [CONTENT], "urls": ["https://example.test/signed"],
            "usage": {"cost": 0.2, "is_byok": False, "unknown": "discard"}}
    seen, timeouts = _wire(monkeypatch, [httpx.Response(202, json=submitted), httpx.Response(200, json=done), _clip()])
    body = api.generation_body(OR, OR_MODEL, "A landscape", duration=6, resolution="1080p", aspect_ratio="9:16",
                               generate_audio=False, provider_policy={"only": ["fixture-upstream"], "data_collection": "deny"})
    pending = api.start_video(OR, body, timeout_sec=0.25)
    assert pending == {"id": "job_001", "status": "pending", "usage": {}, "polling_url": POLL}
    completed = api.poll_video(OR, pending)
    assert completed == {"id": "job_001", "status": "completed", "usage": {"cost": 0.2, "is_byok": False},
                         "polling_url": POLL, "content_url": CONTENT}
    assert completed.source == done  # signed URLs and unknown fields stay in the private reply
    assert api.download_video(OR, completed) == MP4
    assert [(r.method, str(r.url)) for r in seen] == [("POST", OR_BASE + "/videos"), ("GET", POLL), ("GET", CONTENT)]
    assert all(r.headers["authorization"] == "Bearer fixture-key" and r.headers["http-referer"] == "https://example.test/"
               and "cookie" not in r.headers for r in seen)
    assert timeouts[0].as_dict() == dict.fromkeys(("read", "write", "connect", "pool"), 0.25)
    assert json.loads(seen[0].content) == {"model": OR_MODEL, "prompt": "A landscape", "duration": 6,
        "resolution": "1080p", "aspect_ratio": "9:16", "generate_audio": False,
        "provider": {"only": ["fixture-upstream"], "data_collection": "deny"}}


@pytest.mark.parametrize("start_state", ["completed", "in_progress"])
def test_gemini_one_submit_and_retrieve_by_id_only(monkeypatch, start_state):
    complete = {"id": "v1_job", "status": "completed", "steps": [{"type": "model_output", "content": [
        {"type": "video", "mime_type": "video/mp4", "data": ENCODED}]}]}
    replies = [httpx.Response(200, json=complete)] if start_state == "completed" else [
        httpx.Response(200, json={"id": "v1_job", "status": "in_progress", "polling_url": "https://example.test/"}),
        httpx.Response(200, json=complete)]
    seen, _ = _wire(monkeypatch, replies)
    job = _submit(GEMINI, G_MODEL, "A piano", duration=15, resolution="4k", aspect_ratio="9:16")
    if start_state == "in_progress":
        assert job == {"id": "v1_job", "status": "in_progress", "usage": {}}
        job = api.poll_video(GEMINI, job)
    assert job == {"id": "v1_job", "status": "completed", "usage": {}, "mp4": ENCODED}
    assert api.download_video(GEMINI, job) == MP4
    assert [(r.method, str(r.url)) for r in seen] == [("POST", GOOGLE_BASE + "/interactions")] + (
        [("GET", GOOGLE_BASE + "/interactions/v1_job")] if start_state == "in_progress" else [])
    assert all(r.headers["x-goog-api-key"] == "fixture-google" and "api-revision" not in r.headers
               and "authorization" not in r.headers and "cookie" not in r.headers for r in seen)
    assert json.loads(seen[0].content) == {"model": G_MODEL, "input": "A piano", "store": True, "stream": False,
        "background": False, "response_format": {"type": "video", "duration": "15s", "resolution": "4k",
                                                 "aspect_ratio": "9:16", "delivery": "uri"}}


@pytest.mark.parametrize("state", ["ACTIVE", "PROCESSING"])
def test_gemini_file_output_is_read_only_for_its_own_interaction(monkeypatch, state):
    reply = {"id": "v1_job", "status": "completed", "output_video": {"uri": "files/clip-7"},
             "steps": [{"type": "model_output", "content": [{"type": "video", "mime_type": "video/mp4", "uri": FILE}]}]}
    meta = {"name": "files/clip-7", "state": state, "mimeType": "video/mp4", "sizeBytes": str(len(MP4))}
    seen, _ = _wire(monkeypatch, [httpx.Response(200, json=reply), httpx.Response(200, json=meta), _clip()])
    job = _submit(GEMINI, G_MODEL)
    assert job == {"id": "v1_job", "status": "completed", "usage": {}, "file_id": "clip-7"}
    with pytest.raises(ProviderNotDispatched):  # a hand-built receipt cannot name a file
        api.download_video(GEMINI, dict(job))
    assert len(seen) == 1
    if state == "ACTIVE":
        assert api.download_video(GEMINI, job) == MP4
    else:
        with pytest.raises(api.VideoAPIError, match="not an active MP4") as error:
            api.download_video(GEMINI, job)
        assert error.value.file_state == "PROCESSING"
    assert [str(r.url) for r in seen] == [GOOGLE_BASE + "/interactions", FILE] + (
        [FILE + ":download?alt=media"] if state == "ACTIVE" else [])
    assert all(r.headers["x-goog-api-key"] == "fixture-google" for r in seen)


def test_gemini_rejects_a_short_but_playable_file_then_collects_the_same_job(monkeypatch):
    reply = {"id": "v1_job", "status": "completed", "output_video": {"uri": "files/clip-7"}}
    complete = MP4 + b"\x00\x00\x00\x08free"
    meta = {"name": "files/clip-7", "state": "ACTIVE", "sizeBytes": str(len(complete))}
    seen, _ = _wire(monkeypatch, [httpx.Response(200, json=reply), httpx.Response(200, json=meta), _clip(),
                                   httpx.Response(200, json=meta), _clip(complete)])
    job = _submit(GEMINI, G_MODEL)
    with pytest.raises(api.VideoAPIError, match="size") as error:
        api.download_video(GEMINI, job)
    assert error.value.code == "VIDEO_DOWNLOAD_FAILED"
    assert api.download_video(GEMINI, job) == complete
    assert [r.method for r in seen] == ["POST", "GET", "GET", "GET", "GET"]


@pytest.mark.parametrize("reply", [
    {"output_video": {"data": ENCODED}, "steps": [{"type": "model_output", "content": [
        {"type": "video", "mime_type": "video/mp4", "uri": "https://example.test/files/clip-7"}]}]},
    {"output_video": {"uri": "files/clip-7"}, "steps": [{"type": "model_output", "content": [
        {"type": "video", "uri": "files/clip-8"}]}]},
    {"steps": [{"type": "thought", "content": [{"type": "video", "uri": "files/clip-7"}]},
               {"type": "model_output", "content": [{"type": "video", "uri": "files/../clip-7"}]}]},
    {"output_video": {"uri": "files/clip-7", "mime_type": "video/quicktime"}, "steps": [{"type": "model_output",
        "content": [{"type": "video", "mime_type": "video/webm", "uri": FILE}]}]},
])
def test_gemini_ignores_foreign_ambiguous_or_non_mp4_video_references(monkeypatch, reply):
    seen, _ = _wire(monkeypatch, [httpx.Response(200, json={"id": "v1_job", "status": "completed", **reply})])
    job = _submit(GEMINI, G_MODEL)
    assert job == {"id": "v1_job", "status": "completed", "usage": {}}
    with pytest.raises(api.VideoAPIError) as error:
        api.download_video(GEMINI, job)
    assert error.value.code == "VIDEO_DOWNLOAD_FAILED" and len(seen) == 1


def test_failed_jobs_keep_their_counters_and_a_malformed_byok_marker():
    job = api._job("gemini", GOOGLE_BASE, {"id": "v1_job", "status": "requires_action", "usage": {"total_tokens": 9}})
    assert job == {"id": "v1_job", "status": "failed", "usage": {"total_tokens": 9}}
    job = api._job("openrouter", OR_BASE, {"id": "job_001", "status": "failed", "usage": {"cost": 0.4, "is_byok": "no"}})
    assert job["usage"] == {"cost": 0.4, "is_byok": None}  # present but malformed: never read as absent, so never retail


@pytest.mark.parametrize(("target", "change"), [
    (OR, {"duration": True}), (OR, {"duration": 0}), (OR, {"duration": "8"}), (OR, {"duration": 8.0}),
    (OR, {"resolution": "720 p"}), (OR, {"resolution": "hd"}), (OR, {"resolution": 720}),
    (OR, {"aspect_ratio": "16x9"}), (OR, {"aspect_ratio": "0:9"}), (OR, {"generate_audio": 1}),
    (OR, {"model": " "}), (OR, {"prompt": ""}), (GEMINI, {"generate_audio": True}), (GEMINI, {"generate_audio": False}),
])
def test_take_values_are_refused_by_wire_shape(target, change):
    args = {"model": OR_MODEL, "prompt": "A garden", **TAKE, **change}
    with pytest.raises(api.VideoAPIError) as error:
        api.generation_body(target, args.pop("model"), args.pop("prompt"), **args)
    assert error.value.code == "VIDEO_INPUT_INVALID"


def test_documented_ranges_belong_to_the_route_not_the_gateway():
    body = api.generation_body(GEMINI, "fixture-later-video", "A garden", duration=21, resolution="1440p",
                               aspect_ratio="4:3")
    assert body["response_format"] == {"type": "video", "duration": "21s", "resolution": "1440p",
                                       "aspect_ratio": "4:3", "delivery": "uri"}


@pytest.mark.parametrize(("target", "policy"), [
    (OR, {"zdr": True}), (OR, {"only": []}), (OR, {"allow_fallbacks": False}), (OR, {"sort": "price"}),
    (GEMINI, {"only": ["fixture-upstream"]}),
])
def test_unexpressible_generation_policy_never_dispatches(monkeypatch, target, policy):
    seen, _ = _wire(monkeypatch, [])
    with pytest.raises(api.VideoAPIError) as error:
        _submit(target, OR_MODEL, provider_policy=policy)
    assert error.value.code == "VIDEO_POLICY_UNSUPPORTED" and seen == []


@pytest.mark.parametrize("url", [None, "https://example.test/videos/job_001", "https://openrouter.ai/api/v1/videos/job_001",
                                 OR_BASE + "/videos/other"])
def test_job_and_bill_are_retained_without_trusting_provider_locators(monkeypatch, url):
    seen, _ = _wire(monkeypatch, [httpx.Response(202, json={"id": "job_001", "status": "pending", "polling_url": url})])
    pending = _submit(OR, OR_MODEL)
    assert pending == {"id": "job_001", "status": "pending", "usage": {}}
    with pytest.raises(ProviderNotDispatched):
        api.poll_video(OR, pending)
    ended = api._job("openrouter", OR_BASE, {"id": "job_001", "status": "completed", "unsigned_urls": [url],
                                             "usage": {"cost": 0.25}})
    assert ended == {"id": "job_001", "status": "completed", "usage": {"cost": 0.25}}
    with pytest.raises(api.VideoAPIError, match="no authenticated MP4 locator"):
        api.download_video(OR, ended)
    assert len(seen) == 1


def test_poll_receipt_cannot_replace_known_id(monkeypatch):
    other = {"id": "other", "status": "completed", "polling_url": POLL}
    _wire(monkeypatch, [httpx.Response(200, json=other)])
    with pytest.raises(api.VideoAPIError, match="different video job") as error:
        api.poll_video(OR, {"id": "job_001", "status": "pending", "polling_url": POLL})
    assert error.value.body == other


def test_redirect_does_not_repeat_with_credential(monkeypatch):
    seen, _ = _wire(monkeypatch, [httpx.Response(302, headers={"Location": "https://example.test/"})])
    with pytest.raises(api.VideoAPIError) as error:
        api.download_video(OR, {"id": "job_001", "status": "completed", "content_url": CONTENT})
    assert error.value.status_code == 302 and len(seen) == 1 and getattr(error.value, "response", None) is None
    assert str(seen[0].url) == CONTENT and "example.test" not in str(error.value)


@pytest.mark.parametrize(("response", "code", "status", "body", "received"), [
    (httpx.ConnectError("fixture-key"), "VIDEO_NOT_DISPATCHED", None, None, False),
    (httpx.ReadTimeout("fixture-key"), "VIDEO_OUTCOME_UNKNOWN", None, None, False),
    (httpx.Response(503, text="fixture-key"), "VIDEO_OUTCOME_UNKNOWN", 503, None, True),
    (httpx.Response(429, text="fixture-key"), "VIDEO_OUTCOME_UNKNOWN", 429, None, True),
    (httpx.Response(400, json={"error": {"code": 400, "message": "fixture-key refused"}}), "VIDEO_PROVIDER_REJECTED",
     400, {"error": {"code": 400, "message": "fixture-key refused"}}, True),
    (httpx.Response(401), "VIDEO_OUTCOME_UNKNOWN", 401, None, True),
    (httpx.Response(307, headers={"Location": "https://example.test/"}), "VIDEO_OUTCOME_UNKNOWN", 307, None, False),
    (httpx.Response(200, text="fixture-key"), "VIDEO_OUTCOME_UNKNOWN", None, None, False),
])
def test_failure_is_typed_sanitized_and_single_submit(monkeypatch, response, code, status, body, received):
    expected = response.content if received else None
    seen, _ = _wire(monkeypatch, [response])
    with pytest.raises(api.VideoAPIError) as error:
        _submit(OR, OR_MODEL)
    assert (error.value.code, error.value.status_code, error.value.body) == (code, status, body) and len(seen) == 1
    # Only a complete bounded error reply leaves a witness, and the witness carries no request credential or header.
    witness = getattr(error.value, "response", None)
    assert (None if witness is None else witness.content) == expected
    if witness is not None:
        assert witness.status_code == status and set(witness.headers) <= {"content-type", "content-length"}
        assert str(witness.request.url) == OR_BASE + "/videos" and "authorization" not in witness.request.headers
    assert "fixture-key" not in "".join(traceback.format_exception(error.value))
    assert is_pre_dispatch_transport_failure(error.value) == (code == "VIDEO_NOT_DISPATCHED")
    assert api.openrouter_video_create_rejected(error.value, error.value.body) is (status == 400)


REFUSED = {"error": {"code": 402, "message": "Insufficient credits"}}


class _Cut(httpx.SyncByteStream):
    def __iter__(self):
        yield b'{"error": {"code": 402'
        raise httpx.ReadTimeout("read deadline")


@pytest.mark.parametrize(("call", "response", "rejected", "code"), [
    ("create", httpx.Response(402, json=REFUSED), True, "VIDEO_PROVIDER_REJECTED"),
    ("create", httpx.Response(402, json={"error": {"code": "402"}}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(413, json=REFUSED), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(402, json={**REFUSED, "id": "job_001", "status": "failed"}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(429, json={"error": {"code": 429, "metadata": {"job_id": "job_001"}}}),
     False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(402, json={**REFUSED, "usage": {"cost": 0.25}}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(408, json={"error": {"code": 408}}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(499, json={"error": {"code": 499}}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(402, stream=_Cut(), headers={"Content-Type": "application/json"}),
     False, "VIDEO_OUTCOME_UNKNOWN"),
    ("poll", httpx.Response(404, json={"error": {"code": 404}}), False, "VIDEO_PROVIDER_REJECTED"),
    ("gemini", httpx.Response(400, json={"error": {"code": 400}}), False, "VIDEO_PROVIDER_REJECTED"),
    ("gemini", httpx.Response(429, text="no receipt"), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("gemini", httpx.Response(400, json={"error": {"code": 400}, "urls": ["redacted"]}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("gemini", httpx.Response(400, json={"error": {"code": 429}}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("gemini", httpx.Response(408, json={"error": {"code": 408}}), False, "VIDEO_OUTCOME_UNKNOWN"),
    ("gemini", httpx.Response(429, json={"error": {"code": 429}, "id": "v1_job"}), False, "VIDEO_OUTCOME_UNKNOWN"),
    # openrouter_metadata is a job-evidence carrier like metadata, on the envelope and on the error
    ("create", httpx.Response(400, json={"error": {"code": 400}, "openrouter_metadata": {"job_id": "job_9", "status": "pending"}}),
     False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(400, json={"error": {"code": 400, "openrouter_metadata": {"job_id": "job_9"}}}),
     False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(429, json={"error": {"code": 429, "openrouter_metadata": {"status": "in_progress"}}}),
     False, "VIDEO_OUTCOME_UNKNOWN"),
    ("create", httpx.Response(402, json={**REFUSED, "openrouter_metadata": {"polling_url": POLL}}),
     False, "VIDEO_OUTCOME_UNKNOWN"),
])
def test_create_refusal_is_read_only_from_this_errors_own_post_receipt(monkeypatch, call, response, rejected, code):
    seen, _ = _wire(monkeypatch, [response])
    with pytest.raises(api.VideoAPIError) as error:
        if call == "poll":
            api.poll_video(OR, {"id": "job_001", "status": "pending", "polling_url": POLL})
        else:
            _submit(GEMINI if call == "gemini" else OR, OR_MODEL)
    assert (error.value.code, error.value.status_code) == (code, response.status_code) and len(seen) == 1
    assert api.openrouter_video_create_rejected(error.value, error.value.body) is rejected
    if rejected:
        assert not api.openrouter_video_create_rejected(error.value, {"error": {"code": 402}})  # another payload
        copied = api.VideoAPIError(error.value.code, str(error.value), status_code=402)
        copied.response, copied.body = error.value.response, error.value.body
        assert not api.openrouter_video_create_rejected(copied, copied.body)  # a receipt taken from another error


@pytest.mark.parametrize("framing", ["length", "eof"])
@pytest.mark.parametrize(("target", "status", "receipt"), [
    (OR, 202, {"id": "job_001", "status": "pending", "polling_url": POLL, "usage": {"cost": 0.25}}),
    (GEMINI, 200, {"id": "v1_job", "status": "completed", "usage": {"total_tokens": 9}}),
    (OR, 429, {"error": {"code": 429}}),
    (GEMINI, 429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}),
])
def test_create_preserves_complete_streamed_receipts_at_cutoff(monkeypatch, framing, target, status, receipt):
    now = [0.0]
    body = json.dumps(receipt).encode()

    class AtCutoff(httpx.SyncByteStream):
        def __iter__(self):
            if framing == "length":
                yield body[:10]
                now[0] = 1.0
                yield body[10:]
                pytest.fail("a complete Content-Length must not start another read at cutoff")
            else:
                yield body
                now[0] = 1.0  # the read that started before cutoff returned clean EOF

    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: now[0]))
    headers = {"Content-Length": str(len(body))} if framing == "length" else {}
    seen, _ = _wire(monkeypatch, [httpx.Response(status, stream=AtCutoff(), headers=headers)])
    payload = api.generation_body(target, OR_MODEL if target is OR else G_MODEL, "A garden", **TAKE)
    if status == 429:
        with pytest.raises(api.VideoAPIError) as raised:
            api.start_video(target, payload, timeout_sec=1)
        error = raised.value
        assert error.code == "VIDEO_RATE_LIMITED" and error.body == receipt and error.response.content == body
        assert api.openrouter_video_create_rejected(error, error.body) is (target is OR)
    else:
        job = api.start_video(target, payload, timeout_sec=1)
        assert job.source == receipt and job["id"] == receipt["id"] and job["usage"] == receipt["usage"]
    assert len(seen) == 1 and seen[0].method == "POST"


@pytest.mark.parametrize("framing", ["short", "unframed", "transfer-encoding"])
def test_unconfirmed_create_body_at_cutoff_is_not_a_refusal(monkeypatch, framing):
    now = [0.0]
    body = json.dumps(REFUSED).encode()

    class AtCutoff(httpx.SyncByteStream):
        def __iter__(self):
            now[0] = 1.0
            yield body[:-1] if framing == "short" else body
            pytest.fail("do not start an additional read after cutoff to prove this response complete")

    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: now[0]))
    headers = {} if framing == "unframed" else {"Content-Length": str(len(body))}
    if framing == "transfer-encoding":
        headers["Transfer-Encoding"] = "chunked"
    seen, _ = _wire(monkeypatch, [httpx.Response(402, stream=AtCutoff(), headers=headers)])
    with pytest.raises(api.VideoAPIError) as raised:
        api.start_video(OR, api.generation_body(OR, OR_MODEL, "A garden", **TAKE), timeout_sec=1)
    error = raised.value
    assert error.code == "VIDEO_OUTCOME_UNKNOWN" and error.status_code == 402 and error.body is None
    assert getattr(error, "response", None) is None and not api.openrouter_video_create_rejected(error, error.body)
    assert len(seen) == 1


def test_accepted_create_without_status_keeps_the_exact_job_as_pending(monkeypatch):
    accepted = {"id": "job_001", "polling_url": POLL}
    done = {"id": "job_001", "status": "completed", "unsigned_urls": [CONTENT], "usage": {"cost": 0.2, "is_byok": False}}
    seen, _ = _wire(monkeypatch, [httpx.Response(202, json=accepted), httpx.Response(200, json=done), _clip()])
    pending = _submit(OR, OR_MODEL)
    assert pending == {"id": "job_001", "status": "pending", "usage": {}, "polling_url": POLL}  # no cost or outcome invented
    assert pending.source == accepted and "status" not in pending.source  # the private body is unchanged
    completed = api.poll_video(OR, pending)
    assert completed["status"] == "completed" and completed["usage"] == {"cost": 0.2, "is_byok": False}
    assert api.download_video(OR, completed) == MP4
    assert [(r.method, str(r.url)) for r in seen] == [("POST", OR_BASE + "/videos"), ("GET", POLL), ("GET", CONTENT)]


@pytest.mark.parametrize(("status", "reply"), [
    (200, {"id": "job_001", "polling_url": POLL}),  # only HTTP 202 is an acceptance
    (201, {"id": "job_001", "polling_url": POLL}),
    (202, {"id": "job_001"}),
    (202, {"id": "job_001", "polling_url": None}),
    (202, {"id": "job_001", "polling_url": OR_BASE + "/videos/other"}),
    (202, {"id": "job_001", "polling_url": "https://openrouter.ai/api/v1/videos/job_001"}),  # another origin
    (202, {"id": "job_001", "polling_url": POLL + "?index=0"}),
    (202, {"id": "bad id", "polling_url": POLL}),
    (202, {"polling_url": POLL}),
    (202, {"id": "job_001", "polling_url": POLL, "status": None}),  # present but not a state
    (202, {"id": "job_001", "polling_url": POLL, "status": "accepted"}),
    (202, {"id": "job_001", "polling_url": POLL, "error": {"code": 500}}),
    (202, {"id": "job_001", "polling_url": POLL, "unsigned_urls": [CONTENT]}),
    (202, {"id": "job_001", "polling_url": POLL, "urls": ["https://example.test/signed"]}),
])
def test_create_without_a_usable_status_is_not_an_accepted_job(monkeypatch, status, reply):
    seen, _ = _wire(monkeypatch, [httpx.Response(status, json=reply)])
    with pytest.raises(api.VideoAPIError) as error:
        _submit(OR, OR_MODEL)
    assert error.value.code == "VIDEO_OUTCOME_UNKNOWN" and error.value.body == reply and len(seen) == 1


def test_a_poll_reply_without_status_is_never_read_as_pending(monkeypatch):
    _wire(monkeypatch, [httpx.Response(200, json={"id": "job_001", "polling_url": POLL})])
    with pytest.raises(api.VideoAPIError, match="unrecognized job state"):
        api.poll_video(OR, {"id": "job_001", "status": "pending", "polling_url": POLL})


@pytest.mark.parametrize(("target", "status", "receipt"), [
    (OR, 202, {"id": "job_001", "status": "pending", "polling_url": POLL}),
    (OR, 202, {"id": "job_001", "polling_url": POLL}),
    (OR, 429, {"error": {"code": 429}}),
    (GEMINI, 200, {"id": "v1_job", "status": "completed", "usage": {"total_tokens": 9}}),
])
def test_complete_create_reply_after_a_slow_connect_is_kept(monkeypatch, target, status, receipt):
    now = [0.0]
    body = json.dumps(receipt).encode()

    class Immediate(httpx.SyncByteStream):
        def __iter__(self):
            yield body  # one clean read, once the body clock below has started

    def replies():
        now[0] = 2.0  # connect, write and the wait for headers consumed the whole 1 s read window
        response = httpx.Response(status, stream=Immediate(), headers={"Content-Length": str(len(body))})
        assert not response.is_stream_consumed  # a real stream, not pre-buffered: the deadline check still runs
        yield response

    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: now[0]))
    seen, _ = _wire(monkeypatch, replies())
    payload = api.generation_body(target, OR_MODEL if target is OR else G_MODEL, "A garden", **TAKE)
    if status == 429:
        with pytest.raises(api.VideoAPIError) as raised:
            api.start_video(target, payload, timeout_sec=1)
        assert raised.value.body == receipt and json.loads(raised.value.response.content) == receipt
    else:
        job = api.start_video(target, payload, timeout_sec=1)
        assert job.source == receipt and job["id"] == receipt.get("id")
    assert len(seen) == 1


def test_later_reads_still_stop_at_the_reply_window_that_opened_with_the_headers(monkeypatch):
    now = [0.0]
    body = json.dumps({"id": "job_001", "status": "pending", "polling_url": POLL}).encode()

    class Slow(httpx.SyncByteStream):
        def __iter__(self):
            now[0] += 1.0  # the first read lands exactly as the window closes
            yield body[:10]
            pytest.fail("no read may start once the window opened by the headers has closed")

    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: now[0]))
    seen, _ = _wire(monkeypatch, [httpx.Response(202, stream=Slow(), headers={"Content-Length": str(len(body))})])
    with pytest.raises(api.VideoAPIError) as raised:
        api.start_video(OR, api.generation_body(OR, OR_MODEL, "A garden", **TAKE), timeout_sec=1)
    assert raised.value.code == "VIDEO_OUTCOME_UNKNOWN" and len(seen) == 1


def _box(kind, data, *, extended=False):
    if extended:
        return (1).to_bytes(4, "big") + kind + (len(data) + 16).to_bytes(8, "big") + data
    return (len(data) + 8).to_bytes(4, "big") + kind + data


def _movie(handler=b"vide"):
    return _box(b"moov", _box(b"trak", _box(b"mdia", _box(b"hdlr", bytes(8) + handler + bytes(13)))))


def _download_fixture(monkeypatch, target, data):
    if target is OR:
        _wire(monkeypatch, [_clip(data)])
        return api.download_video(OR, {"id": "job_001", "status": "completed", "content_url": CONTENT})
    job = api._job("gemini", GOOGLE_BASE,
                   {"id": "v1_job", "status": "completed", "steps": [{"type": "model_output", "content": [
                       {"type": "video", "mime_type": "video/mp4", "data": base64.b64encode(data).decode()}]}]})
    return api.download_video(GEMINI, job)


@pytest.mark.parametrize("target", [OR, GEMINI])
@pytest.mark.parametrize("data", [
    pytest.param(FTYP, id="file-type-only"),
    pytest.param(FTYP + _movie(b"soun") + _box(b"mdat", b"data"), id="audio-only"),
    pytest.param(FTYP + _movie() + _box(b"mdat", b""), id="empty-media"),
    pytest.param(MP4 + bytes.fromhex("000000106672656501"), id="truncated-trailing-box"),
])
def test_clip_requires_video_track_media_and_complete_boxes(monkeypatch, target, data):
    with pytest.raises(api.VideoAPIError) as raised:
        _download_fixture(monkeypatch, target, data)
    assert raised.value.code == "VIDEO_DOWNLOAD_FAILED"


@pytest.mark.parametrize("target", [OR, GEMINI])
def test_clip_accepts_fragmented_container_without_decoding_samples(monkeypatch, target):
    # Structural test only; the normal MP4 used by both API paths is a playable fixture.
    fragment = _box(b"moof", _box(b"mfhd", bytes.fromhex("0000000000000001")))
    data = FTYP + _movie() + fragment + _box(b"mdat", b"data", extended=True)
    assert _download_fixture(monkeypatch, target, data) == data


def test_clip_bound_matches_send_video_and_holds_without_content_length(monkeypatch):
    from ouroboros.tools.core_artifacts import _MAX_VIDEO_FILE_BYTES

    assert api.MAX_VIDEO_BYTES == _MAX_VIDEO_FILE_BYTES  # a deliverable paid clip is never refused here

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield MP4
            yield MP4

    monkeypatch.setattr(api, "MAX_VIDEO_BYTES", len(MP4))
    seen, _ = _wire(monkeypatch, [httpx.Response(200, stream=Stream(), headers={"Content-Type": "video/mp4"})])
    with pytest.raises(api.VideoAPIError) as error:
        api.download_video(OR, {"id": "job_001", "status": "completed", "content_url": CONTENT})
    assert error.value.code == "VIDEO_DOWNLOAD_FAILED" and len(seen) == 1


def test_public_read_and_credentials_reach_only_their_official_api(monkeypatch):
    seen, _ = _wire(monkeypatch, [httpx.Response(200, json={"data": []})])
    assert api.request_json("GET", "https://openrouter.ai/api/v1/videos/models", {}, timeout_sec=1) == {"data": []}
    assert "authorization" not in seen[0].headers and "x-goog-api-key" not in seen[0].headers
    for url, headers, body in [
        ("https://example.test/api/v1/videos/models", {}, None),
        ("http://openrouter.ai/api/v1/videos/models", {}, None),
        ("https://openrouter.ai.example.test/api/v1/videos/models", {}, None),
        ("https://openrouter.ai/api/v1/../v1/keys", {}, None),
        (FILE + "#fragment", {}, None),
        ("https://openrouter.ai/api/v1/videos/models", {"x-goog-api-key": "fixture-google"}, None),
        (GOOGLE_BASE + "/interactions/v1_job", {"Authorization": "Bearer fixture-key"}, None),
        (OR_BASE + "/videos/models", {}, {"query": "a GET carries no body"}),
    ]:
        with pytest.raises(ProviderNotDispatched):
            api.request_json("GET", url, headers, body=body)
    assert len(seen) == 1


@pytest.mark.parametrize(("target", "change"), [
    (OR, {"input_references": [{"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}]}),
    (OR, {"prompt": ["A garden"]}),
    (GEMINI, {"input": [{"type": "image", "uri": "files/clip-7"}, {"type": "text", "text": "A garden"}]}),
    (GEMINI, {}),  # a text body over the request bound set below
])
def test_only_bounded_text_bodies_are_submitted(monkeypatch, target, change):
    seen, _ = _wire(monkeypatch, [])
    if not change:
        monkeypatch.setattr(api, "_MAX_REQUEST_BYTES", 10)
    body = {**api.generation_body(target, G_MODEL, "A garden", **TAKE), **change}
    with pytest.raises(ProviderNotDispatched) as error:
        api.start_video(target, body)
    assert error.value.code == "VIDEO_INPUT_INVALID" and seen == []
