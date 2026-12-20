"""Fixture-based request, reply, and custody tests; no provider credentials or sockets."""

import base64
import json
import traceback

import httpx
import pytest

from ouroboros.gateways import video_api as api
from ouroboros.transport_custody import ProviderNotDispatched, is_pre_dispatch_transport_failure
from tests._safety_fixtures import settings_install as install

OR_BASE = "https://eu.openrouter.ai/api/v1"
GOOGLE_BASE = "https://generativelanguage.googleapis.com/v1beta"
OR = {"video_backend": "openrouter", "base_url": OR_BASE + "/", "api_key": "fixture-key",
      "default_headers": {"http-referer": "https://example.test/", "X-OpenRouter-Title": "Fixture",
                          "authorization": "wrong", "cookie": "wrong"}}
GEMINI = {"video_backend": "gemini", "base_url": GOOGLE_BASE + "/openai/", "api_key": "fixture-google",
          "default_headers": {"authorization": "wrong", "cookie": "wrong"}}
MP4 = bytes.fromhex("000000186674797069736f6d0000000069736f6d69736f32")
ENCODED = base64.b64encode(MP4).decode()
OR_MODEL = "google/veo-3.1"
G_MODEL = "gemini-omni-1.2-flash"
POLL = OR_BASE + "/videos/job_001"
CONTENT = POLL + "/content?index=0"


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


def _submit(target, model, prompt, **kwargs):
    return api.start_video(target, api.generation_body(target, model, prompt, **kwargs))


@pytest.mark.parametrize(('finish', 'expected'), [
    ('stop', 'OK'), ('commentary', 'VIDEO_RESULT_INVALID'), (None, 'VIDEO_OUTCOME_UNKNOWN')])
def test_approved_chat_keeps_raw_reply_and_exact_price_binding(install, tmp_path, monkeypatch, finish, expected):
    from ouroboros import openrouter_cost as cost, owner_quiz, usage_store
    from ouroboros.observability import read_call_payload
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from ouroboros.video_routes import VIDEO_MODEL_SETTINGS
    from scripts.reconcile_openrouter_cost import reconcile_selected

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', lambda *_: pytest.fail('unexpected live request'))
    monkeypatch.setattr('ouroboros.safety.check_safety', lambda *a, **kw: (True, ''))
    monkeypatch.setenv('OPENROUTER_API_KEY', 'fixture-key')
    install.write_text(json.dumps({VIDEO_MODEL_SETTINGS['read']: 'openrouter::google/gemini-helium'}), encoding='utf-8')
    repo, workspace = tmp_path / 'repo', tmp_path / 'workspace'
    repo.mkdir()
    workspace.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=install.parent, task_id='video-chat',
                      workspace_root=workspace, workspace_mode='external')
    ctx.current_chat_id = 1
    ctx.owner_wait_callback = lambda *_a, **_kw: None
    write_task_result(ctx.drive_root, ctx.task_id, STATUS_RUNNING, chat_id=1)
    registry = ToolRegistry(repo, ctx.drive_root)
    registry.set_context(ctx)
    (workspace / 'clip.mp4').write_bytes(MP4)
    args = {'file_path': 'clip.mp4', 'prompt': 'What happened?'}
    source = {'id': 'gen-42', 'choices': [{'finish_reason': finish, 'message': {'content': 'One bird'}}],
              'usage': {'prompt_tokens': 90, 'completion_tokens': 2, 'response_finish_reason': 'stop'}}
    if finish is None:  # On an HTTP failure, only the header identifies this generation.
        source = {'error': {'code': 502, 'message': 'private failure'}}
        response = httpx.Response(502, json=source, headers={'x-generation-id': 'gen-42'})
    else:
        response = httpx.Response(200, json=source)
    seen, _ = _wire(monkeypatch, [response])
    first = registry.execute_result('inspect_video', args)
    questions = owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)
    assert len(questions) == 1, first
    (quiz_id,) = questions
    assert not seen and owner_quiz.record_answered(ctx.drive_root, ctx.task_id, quiz_id=quiz_id,
                                                   option_index=0, request_id='approved')['ok']
    ctx._owner_wait_requested = ''
    result = registry.execute_result('inspect_video', args)
    assert result.code == expected and ('One bird' in result.text) == (expected == 'OK'), result
    assert 'private failure' not in result.text
    assert [request.method for request in seen] == ['POST']
    attempt = json.loads((result.producer_text or result.text).rsplit('\n', 1)[1])['request_id']
    assert read_call_payload(ctx.drive_root, task_id=ctx.task_id, call_id=attempt + '_video_response')[1] == source
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(attempt)
    assert not row.get('cost_final') and row.get('cost_usd') is None
    assert row['provider_receipt_binding'] == {**cost.binding_for_target({
        'provider': 'openrouter', 'base_url': 'https://openrouter.ai/api/v1', 'api_key': 'fixture-key'}),
        'generation_id': 'gen-42'}
    assert reconcile_selected(ctx.drive_root, [attempt])[0]['binding_available']
    receipt = cost.retain_generation_receipt(ctx.drive_root, row, {'data': {'id': 'gen-42', 'total_cost': 0.21}})
    priced = cost.apply_retained_receipt(ctx.drive_root, attempt, receipt, expected_revision=row['revision'])
    assert priced['status'] == 'applied' and priced['row']['cost_usd'] == 0.21


def test_sealed_chat_refuses_stream_tools_and_redirects(monkeypatch):
    body = api.analysis_body(OR, 'google/gemini-3.8-flash', 'Inspect', MP4, 'video/mp4')
    seen, _ = _wire(monkeypatch, [httpx.Response(307, headers={'Location': 'https://other.invalid'})])
    for changed in (dict(body, stream=True), dict(body, tools=[{'type': 'function'}])):
        with pytest.raises(ProviderNotDispatched):
            api.read_video(OR, changed)
    assert not seen
    with pytest.raises(api.VideoAPIError) as error:
        api.read_video(OR, body)
    assert len(seen) == 1 and error.value.status_code == 307


def test_openrouter_inline_video_wire(monkeypatch):
    source = {"choices": [{"message": {"content": "Many things happened."}}],
              "usage": {"prompt_tokens": 30, "completion_tokens": 7, "cost": 0.125, "discard": "not usage"}}
    seen, timeouts = _wire(monkeypatch, [httpx.Response(200, json=source)])
    body = api.analysis_body(OR, "google/gemini-3.8-flash", "What happened?", MP4, "video/mp4", {"zdr": True})
    result = api.read_video(OR, body, timeout_sec=0.25)
    assert result == source and api.analysis_text('openrouter', result) == 'Many things happened.'
    request, = seen
    assert request.method == "POST"
    assert str(request.url) == OR_BASE + "/chat/completions"
    assert request.headers["authorization"] == "Bearer fixture-key"
    assert request.headers["http-referer"] == "https://example.test/"
    assert "cookie" not in request.headers
    assert timeouts[0].as_dict() == dict.fromkeys(("read", "write", "connect", "pool"), 0.25)
    assert json.loads(request.content) == {
        "model": "google/gemini-3.8-flash", "stream": False, "provider": {"zdr": True},
        "plugins": [{"id": "context-compression", "enabled": False}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "What happened?"},
                     {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{ENCODED}"}}]}],
    }


def test_gemini_inline_video_wire_and_no_retention(monkeypatch):
    reply = {"status": "completed", "steps": [{"type": "thought", "content": [{"type": "text", "text": "private"}]},
             {"type": "model_output", "content": [{"type": "text", "text": "First"},
                                                   {"type": "text", "text": "Second"}]}],
             "usage": {"total_input_tokens": 80, "total_output_tokens": 2}}
    seen, _ = _wire(monkeypatch, [httpx.Response(200, json=reply)])
    result = api.read_video(GEMINI, api.analysis_body(GEMINI, "gemini-3.8-flash", "What happened?", MP4, "video/mp4"))
    assert result == reply and api.analysis_text('gemini', result) == 'First\nSecond'
    request, = seen
    assert request.method == "POST" and str(request.url) == GOOGLE_BASE + "/interactions"
    assert request.headers["x-goog-api-key"] == "fixture-google"
    assert request.headers["api-revision"] == "2026-05-20"
    assert "authorization" not in request.headers and "cookie" not in request.headers
    assert json.loads(request.content) == {"model": "gemini-3.8-flash", "store": False, "stream": False,
        "input": [{"type": "video", "mime_type": "video/mp4", "data": ENCODED},
                  {"type": "text", "text": "What happened?"}]}


def test_openrouter_submit_poll_and_download_same_regional_job(monkeypatch):
    job = {"id": "job_001", "polling_url": POLL, "status": "pending"}
    done = {**job, "status": "completed", "unsigned_urls": [CONTENT], "urls": ["https://example.test/signed"],
            "usage": {"cost": 0.2, "is_byok": False, "unknown": "discard"}}
    seen, _ = _wire(monkeypatch, [httpx.Response(202, json=job), httpx.Response(200, json=done),
                                  httpx.Response(200, content=MP4, headers={"Content-Type": "video/mp4"})])
    pending = _submit(OR, OR_MODEL, "A landscape", provider_policy={"only": ["google-vertex"], "data_collection": "deny"})
    assert pending == {"id": job["id"], "status": job["status"], "usage": {}}
    completed = api.poll_video(OR, pending)
    assert completed == {"id": "job_001", "status": "completed", "content_url": CONTENT,
                         "usage": {"cost": 0.2, "is_byok": False}}
    assert api.download_video(OR, completed) == MP4
    assert [(r.method, str(r.url)) for r in seen] == [
        ("POST", OR_BASE + "/videos"), ("GET", POLL), ("GET", CONTENT)]
    assert all(r.headers["authorization"] == "Bearer fixture-key" for r in seen)
    assert json.loads(seen[0].content) == {"model": OR_MODEL, "prompt": "A landscape", "duration": 8,
        "resolution": "720p", "aspect_ratio": "16:9", "provider": {"only": ["google-vertex"], "data_collection": "deny"}}


@pytest.mark.parametrize("start_state", ["completed", "in_progress"])
def test_gemini_one_submit_and_retrieve_by_id_only(monkeypatch, start_state):
    complete = {"id": "v1_job", "status": "completed", "steps": [{"type": "model_output", "content": [
        {"type": "video", "mime_type": "video/mp4", "data": ENCODED}]}]}
    responses = [httpx.Response(200, json=complete)] if start_state == "completed" else [
        httpx.Response(200, json={"id": "v1_job", "status": "in_progress", "polling_url": "https://example.test/"}),
        httpx.Response(200, json=complete)]
    seen, _ = _wire(monkeypatch, responses)
    job = _submit(GEMINI, G_MODEL, "A piano")
    assert job["status"] == start_state
    if start_state == "in_progress":
        assert job == {"id": "v1_job", "status": "in_progress", "usage": {}}
        job = api.poll_video(GEMINI, job)
        assert seen[1].method == "GET" and str(seen[1].url) == GOOGLE_BASE + "/interactions/v1_job"
    assert job == {"id": "v1_job", "status": "completed", "usage": {}, "mp4": ENCODED}
    assert api.download_video(GEMINI, job) == MP4
    assert [r.method for r in seen] == (["POST", "GET"] if start_state == "in_progress" else ["POST"])
    assert json.loads(seen[0].content) == {"model": G_MODEL, "input": "A piano", "store": True,
        "stream": False, "background": False,
        "response_format": {"type": "video", "duration": "8s", "resolution": "720p", "aspect_ratio": "16:9", "delivery": "uri"}}


@pytest.mark.parametrize("policy", [{"zdr": True}, {"only": []}, {"allow_fallbacks": False}, {"sort": "price"}])
def test_unexpressible_generation_policy_never_dispatches(monkeypatch, policy):
    seen, _ = _wire(monkeypatch, [])
    with pytest.raises(api.VideoAPIError) as error:
        _submit(OR, OR_MODEL, "A garden", provider_policy=policy)
    assert error.value.code == "VIDEO_POLICY_UNSUPPORTED" and seen == []


@pytest.mark.parametrize("url", [None, "https://example.test/videos/job_001", OR_BASE + "/videos/other"])
def test_job_and_bill_are_retained_without_trusting_provider_locators(monkeypatch, url):
    submitted = {"id": "job_001", "status": "pending", "polling_url": url}
    ended = {**submitted, "status": "completed", "unsigned_urls": [url], "usage": {"cost": 0.25}}
    seen, _ = _wire(monkeypatch, [httpx.Response(202, json=submitted), httpx.Response(200, json=ended)])
    pending = _submit(OR, OR_MODEL, "Garden")
    job = api.poll_video(OR, pending)
    assert str(seen[1].url) == POLL
    assert job == {"id": "job_001", "status": "completed", "usage": {"cost": 0.25}}
    with pytest.raises(api.VideoAPIError, match="no authenticated MP4 locator"):
        api.download_video(OR, job)
    assert len(seen) == 2


def test_poll_receipt_cannot_replace_known_id(monkeypatch):
    _wire(monkeypatch, [httpx.Response(200, json={"id": "other", "status": "completed", "polling_url": POLL})])
    with pytest.raises(api.VideoAPIError, match="different video job"):
        api.poll_video(OR, {"id": "job_001", "status": "pending", "polling_url": POLL})


def test_redirect_does_not_repeat_with_credential(monkeypatch):
    seen, _ = _wire(monkeypatch, [httpx.Response(302, headers={"Location": "https://example.test/"})])
    with pytest.raises(api.VideoAPIError) as error:
        api.download_video(OR, {"id": "job_001", "status": "completed", "content_url": CONTENT})
    assert error.value.status_code == 302 and len(seen) == 1
    assert str(seen[0].url) == CONTENT and "example.test" not in str(error.value)


@pytest.mark.parametrize(("response", "code", "status"), [
    (httpx.ConnectError("fixture-key"), "VIDEO_NOT_DISPATCHED", None),
    (httpx.ReadTimeout("fixture-key"), "VIDEO_OUTCOME_UNKNOWN", None),
    (httpx.Response(503, text="fixture-key"), "VIDEO_OUTCOME_UNKNOWN", 503),
    (httpx.Response(429, text="fixture-key"), "VIDEO_RATE_LIMITED", 429),
    (httpx.Response(200, text="fixture-key"), "VIDEO_OUTCOME_UNKNOWN", None),
])
def test_failure_is_typed_sanitized_and_single_submit(monkeypatch, response, code, status):
    seen, _ = _wire(monkeypatch, [response])
    with pytest.raises(api.VideoAPIError) as error:
        _submit(OR, OR_MODEL, "A garden")
    assert error.value.code == code and error.value.status_code == status and len(seen) == 1
    assert "fixture-key" not in "".join(traceback.format_exception(error.value))
    assert is_pre_dispatch_transport_failure(error.value) == (code == "VIDEO_NOT_DISPATCHED")


def test_result_byte_limit_without_content_length(monkeypatch):
    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield MP4
            yield MP4

    monkeypatch.setattr(api, "MAX_VIDEO_BYTES", len(MP4))
    seen, _ = _wire(monkeypatch, [httpx.Response(200, stream=Stream(), headers={"Content-Type": "video/mp4"})])
    with pytest.raises(api.VideoAPIError) as error:
        api.download_video(OR, {"id": "job_001", "status": "completed", "content_url": CONTENT})
    assert error.value.code == "VIDEO_DOWNLOAD_FAILED" and len(seen) == 1


def test_missing_text_preserves_original_envelope(monkeypatch):
    _wire(monkeypatch, [httpx.Response(200, json={"usage": {"cost": 0, "unknown": "discard"}})])
    result = api.read_video(OR, api.analysis_body(OR, "google/gemini-3.8-flash", "What happened?", MP4, "video/mp4"))
    assert result == {'usage': {'cost': 0, 'unknown': 'discard'}} and api.analysis_text('openrouter', result) is None


def test_inline_request_bound_applies_to_encoded_body(monkeypatch):
    seen, _ = _wire(monkeypatch, [])
    monkeypatch.setattr(api, "_MAX_REQUEST_BYTES", len(ENCODED))
    with pytest.raises(api.VideoAPIError) as error:
        api.read_video(GEMINI, api.analysis_body(GEMINI, "gemini-3.8-flash", "What happened?", MP4, "video/mp4"))
    assert error.value.code == "VIDEO_INPUT_INVALID" and seen == []


def test_gemini_does_not_use_sdk_or_uri_fields_as_inline_video(monkeypatch):
    reply = {"id": "v1_job", "status": "completed", "output_video": {"data": ENCODED},
             "steps": [{"type": "model_output", "content": [{"type": "video", "mime_type": "video/mp4",
                        "uri": "https://example.test/video"}]}]}
    seen, _ = _wire(monkeypatch, [httpx.Response(200, json=reply)])
    job = _submit(GEMINI, G_MODEL, "A piano")
    assert job == {"id": "v1_job", "status": "completed", "usage": {}}
    with pytest.raises(api.VideoAPIError) as error:
        api.download_video(GEMINI, job)
    assert error.value.code == "VIDEO_DOWNLOAD_FAILED" and len(seen) == 1
