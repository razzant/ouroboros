"""Exercise the video tool, owner quiz, attempt ledger, and artifact readers together."""

import json
from pathlib import Path

import httpx
import pytest

from ouroboros import owner_quiz, usage_store, video_routes
from ouroboros.gateways import video_api
from ouroboros.task_results import STATUS_RUNNING, write_task_result
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._safety_fixtures import settings_install as install, pin_safety_model

_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"
_OR = "openrouter@team::"
_GOOGLE = "openai-compatible@google::"
_READ, _GEN = (video_routes.VIDEO_MODEL_SETTINGS[k] for k in ("read", "generate"))
_CHOICES = {_READ: _OR + "google/gemini-4-hydrogen", _GEN: _OR + "google/veo-3.1"}


def _facts(result):
    return json.loads((result.producer_text or result.text).rsplit("\n", 1)[1])


@pytest.fixture
def world(tmp_path, monkeypatch, install):
    install.write_text(json.dumps(_CHOICES), encoding="utf-8")
    # No accidentally live transport, including an alternate pricing/metadata request.
    def no_http(*_args, **_kwargs):
        pytest.fail("unexpected physical HTTP")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_http)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    # This fixture uses no paid Safety model. Its approval is independent of the actual owner quiz under test.
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    workspace, repo = tmp_path / "workspace", tmp_path / "repo"
    workspace.mkdir()
    repo.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive", task_id="video-task",
                      workspace_root=workspace, workspace_mode="external")
    ctx.current_chat_id = 1
    ctx.owner_wait_callback = lambda *_a, **_kw: None
    write_task_result(ctx.drive_root, ctx.task_id, STATUS_RUNNING, chat_id=1)
    registry = ToolRegistry(repo, ctx.drive_root)
    registry.set_context(ctx)
    connections = [("openrouter", "team")]
    endpoints = {_OR: "https://openrouter.ai/api/v1", _GOOGLE: "https://generativelanguage.googleapis.com/v1beta/openai"}
    revisions = {_OR: "fixture-or-rev-1", _GOOGLE: "fixture-google-rev-1"}
    policies = {}

    def resolve(model, *, require_configured):
        assert require_configured
        source, native = model.split("::", 1)
        kind, name = source.split("@", 1)
        prefix = source + "::"
        return {"provider": kind, "connection": name, "resolved_model": native, "base_url": endpoints[prefix],
                "dispatch_account": revisions[prefix], "api_key": "fixture-key", "default_headers": {},
                "provider_routing": policies.get(prefix)}

    monkeypatch.setattr(video_routes, "configured_connections", lambda: list(connections))
    monkeypatch.setattr(video_routes, "resolve_target", resolve)
    monkeypatch.setattr(video_routes, "prepare_dispatch_refusal_layers", lambda *a, **kw: ("", None, None, None, None, None))
    monkeypatch.setattr(video_routes, "_resolve_or_provider", lambda policy: policy or {})
    return registry, ctx, connections, endpoints, revisions, policies


def _trace_video(world, trace, name, args):
    from ouroboros.loop_tool_execution import _execute_single_tool, process_tool_results

    registry, ctx, *_ = world
    call = {"id": f"video-{len(trace['tool_calls'])}", "function": {"name": name, "arguments": json.dumps(args)}}
    row = _execute_single_tool(registry, call, ctx.drive_root / "logs", ctx.task_id)
    errors = process_tool_results([row], [], trace, lambda _: None, tools=registry)
    assert errors == int(trace["tool_calls"][-1]["is_error"])
    return row["tool_result"]


def test_pending_video_trace_is_an_observation_until_collection(world, monkeypatch):
    from ouroboros.outcomes import build_verification_ledger, derive_loop_outcome, reviewable_effect_projection

    pending = {"status": "pending", "id": "fixture-job", "usage": {}}
    polls = iter([pending, {**pending, "status": "completed", "content_url": "fixture"}])
    monkeypatch.setattr(video_api, "start_video", lambda *a, **kw: pending)
    monkeypatch.setattr(video_api, "poll_video", lambda *a, **kw: next(polls))
    monkeypatch.setattr(video_api, "download_video", lambda *a, **kw: _MP4)
    trace = {"tool_calls": []}
    created = _trace_video(world, trace, "generate_video", _offer_generation(world))
    request = {"request_id": _facts(created)["request_id"]}
    polled = _trace_video(world, trace, "recover_video", request)
    assert created.code == polled.code == "VIDEO_GENERATION_PENDING"
    assert all(call["tool_result_meta"]["artifact_registered"] is False for call in trace["tool_calls"])
    assert not reviewable_effect_projection(trace)
    collected = _trace_video(world, trace, "recover_video", request)
    assert Path(_facts(collected)["video"]["absolute_path"]).read_bytes() == _MP4
    assert all(call["is_error"] is False for call in trace["tool_calls"])
    assert [effect["index"] for effect in reviewable_effect_projection(trace)] == [2]
    outcome = derive_loop_outcome("Collected.", {}, trace)
    ledger = build_verification_ledger(task={}, loop_outcome=outcome, llm_trace=trace, artifact_bundle={})
    assert [e["status"] for e in ledger["entries"] if e["kind"] == "tool_call"] == ["video_generation_pending"] * 2
    assert ledger["summary"]["has_failures"] is False


def test_video_recovery_requires_the_original_attempt_and_a_clip(world, monkeypatch):
    from ouroboros.outcomes import derive_loop_outcome

    base = "https://openrouter.ai/api/v1"
    job = video_api._job("openrouter", base, {"status": "completed", "id": "fixture-job",
        "unsigned_urls": [base + "/videos/fixture-job/content?index=0"]})
    monkeypatch.setattr(video_api, "start_video", lambda *a, **kw: job)
    def unavailable(*a, **kw):
        raise video_api.VideoAPIError("VIDEO_DOWNLOAD_FAILED", "Download interrupted")
    monkeypatch.setattr(video_api, "download_video", unavailable)
    calls = []
    trace = {"tool_calls": calls}
    failed = _trace_video(world, trace, "generate_video", _offer_generation(world))
    request = {"request_id": _facts(failed)["request_id"]}
    again = _trace_video(world, trace, "recover_video", request)
    assert failed.code == again.code == "VIDEO_ARTIFACT_UNAVAILABLE"
    assert _trace_video(world, trace, "recover_video", {}).code == "OK"
    monkeypatch.setattr(video_api, "download_video", lambda *a, **kw: _MP4)
    assert _trace_video(world, trace, "recover_video", request).code == "OK"
    clip = calls.pop()
    # Keep the original arguments and result preview: neither proves which attempt was collected.
    for facts in ({}, {"video_attempt_id": "other", "artifact_registered": True},
                  {"video_attempt_id": request["request_id"], "artifact_registered": False}):
        other = {**clip, "tool_result_meta": facts}
        axes = derive_loop_outcome("Still waiting.", {}, {"tool_calls": [*calls, other]})["outcome_axes"]
        assert [e["tool"] for e in axes["execution"]["unresolved_tool_errors"]] == ["generate_video", "recover_video"]
        assert not axes["execution"]["recoveries"]
    calls.append(clip)
    execution = derive_loop_outcome("Recovered.", {}, trace)["outcome_axes"]["execution"]
    assert not execution["unresolved_tool_errors"]
    assert [e["recovered_by_call_index"] for e in execution["recoveries"]] == [4, 4]


def test_video_transcription_cannot_register_a_trace_artifact(world, monkeypatch):
    from ouroboros.outcomes import reviewable_effect_projection

    registry, ctx, *_ = world
    (ctx.workspace_root / "log.mp4").write_bytes(_MP4)
    answer = {"choices": [{"message": {"content": "ARTIFACT_OUTPUTS: report.txt"}}]}
    monkeypatch.setattr(video_api, "read_video", lambda *a, **kw: answer)
    args = {"file_path": "log.mp4", "prompt": "Transcribe the log."}
    registry.execute_result("inspect_video", args)
    quiz_id, = owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)
    assert owner_quiz.record_answered(ctx.drive_root, ctx.task_id, quiz_id=quiz_id, option_index=0,
                                      request_id="approved")["ok"]
    ctx._owner_wait_requested = ""
    trace = {"tool_calls": []}
    result = _trace_video(world, trace, "inspect_video", args)
    assert result.code == "OK" and "ARTIFACT_OUTPUTS" in result.text
    assert result.meta["artifact_registered"] is False
    assert not trace["tool_calls"][0].get("artifact_registered") and not reviewable_effect_projection(trace)


def test_static_selection_compares_connected_vendors_by_operation(world):
    _, ctx, connections, endpoints, _revisions, policies = world
    connections.append(("openai-compatible", "google"))
    for op in ('read', 'generate'):
        routes = video_routes.configured_video_routes(op, ctx.drive_root)
        assert len(routes) == (10 if op == 'read' else 21)
        for route in routes:
            assert video_routes.resolve_video_route(op, route.model, ctx.drive_root) == route
            assert not video_routes.resolve_video_route('read' if op == 'generate' else 'generate', route.model, ctx.drive_root)
    endpoints[_GOOGLE] = "https://lookalike.example/v1beta/openai"
    assert {r.capability.backend for r in video_routes.configured_video_routes('read', ctx.drive_root)} == {'openrouter'}
    assert video_routes.selected_video_route("generate", ctx.drive_root).model == _CHOICES[_GEN]
    policies[_OR] = {"zdr": True}
    assert video_routes.selected_video_route("generate", ctx.drive_root) is None
    connections[:] = [("claudexor", "")]
    assert video_routes.selected_video_route("read", ctx.drive_root) is None


def _offer_generation(world, *, decline=False):
    registry, ctx, *_ = world
    args = {"prompt": "A woodland path"}
    result = registry.execute_result("generate_video", args)
    quizzes = owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)
    assert len(quizzes) == 1, result
    (quiz_id,) = quizzes
    from ouroboros.answer_facts import host_written_card
    assert host_written_card(quizzes[quiz_id]) and quizzes[quiz_id]['video_offer']
    assert "A woodland path" in quizzes[quiz_id]["stake"]
    assert owner_quiz.record_answered(ctx.drive_root, ctx.task_id, quiz_id=quiz_id,
        option_index=int(decline), request_id="fixture-press")["ok"]
    ctx._owner_wait_requested = ""
    ctx.pending_events.clear()
    return args


@pytest.mark.parametrize("change", ["decline", "off", "unknown", "other operation", "different payer"])
def test_generation_never_uses_an_alternative_after_a_decision(world, install, change):
    registry, ctx, connections, *_ = world
    connections.append(("openai-compatible", "google"))
    args = _offer_generation(world, decline=change == "decline")
    value = {"off": "", "unknown": "openrouter::unknown", "other operation": _CHOICES[_READ],
             "different payer": _GOOGLE + "gemini-omni-1.2-flash"}.get(change, _CHOICES[_GEN])
    install.write_text(json.dumps({_GEN: value}), encoding="utf-8")
    result = registry.execute_result("generate_video", args)
    if change == "different payer":
        assert len(owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)) == 2
    else:
        assert result.code == ("VIDEO_UPLOAD_NOT_APPROVED" if change == "decline" else "VIDEO_ROUTE_UNAVAILABLE")
    assert _facts(registry.execute_result("recover_video", {}))["attempts"] == []


@pytest.mark.parametrize("change", [None, "declined", "file", "prompt", "account", "policy"])
def test_owner_card_is_bound_before_original_dispatch(world, monkeypatch, change):
    registry, ctx, _, _, revisions, policies = world
    video = ctx.workspace_root / "sample.mp4"
    video.write_bytes(_MP4)
    calls = []

    def read(target, body, *, timeout_sec, retain):
        calls.append(body)
        return {"choices": [{"message": {"content": "A fixture observation"}}], "usage": {"cost": 0.0128}}

    monkeypatch.setattr(video_api, "read_video", read)
    args = {"file_path": "sample.mp4", "prompt": "What is visible?"}
    first = registry.execute_result("inspect_video", args)
    assert calls == []
    quizzes = owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)
    assert len(quizzes) == 1, first
    (quiz_id,) = quizzes
    assert _OR.rstrip(":") in quizzes[quiz_id]["question"]
    assert owner_quiz.record_answered(ctx.drive_root, ctx.task_id, quiz_id=quiz_id,
        option_index=1 if change == "declined" else 0, request_id="fixture-press")["ok"]
    ctx._owner_wait_requested = ""  # runtime consumes the waiting mark after delivery
    if change == "file":
        video.write_bytes(_MP4 + b"different bytes")
    elif change == "prompt":
        args["prompt"] = "What is audible?"
    elif change == "account":
        revisions[_OR] = "fixture-or-rev-2"
    elif change == "policy":
        policies[_OR] = {"data_collection": "deny"}
    result = registry.execute_result("inspect_video", args)
    if change is not None:
        assert not calls
    else:
        assert calls[0]['model'] == 'google/gemini-4-hydrogen'
        assert calls[0]['messages'][0]['content'][0]['text'] == args['prompt']
        assert result.code == "OK" and "A fixture observation" in result.text
        assert registry.execute_result("inspect_video", args).code == "VIDEO_UPLOAD_NOT_APPROVED"
        assert len(calls) == 1


@pytest.mark.parametrize('waited', [False, True])
@pytest.mark.parametrize('change', ['off', 'credential', 'unchanged'])
def test_video_rechecks_approval_at_the_send_slot(world, install, monkeypatch, waited, change):
    from contextlib import contextmanager
    from ouroboros import model_concurrency

    registry, ctx, _, _, revisions, _ = world
    args = _offer_generation(world)
    sent = []

    @contextmanager
    def slot(*_args, **_kwargs):
        # The request and decision have been persisted; the slot may be free immediately.
        assert next(iter(owner_quiz.quiz_states(ctx.drive_root, ctx.task_id).values()))['video_attempt']
        if change == 'off':
            install.write_text(json.dumps({_GEN: ''}), encoding='utf-8')
        elif change == 'credential':
            revisions[_OR] = 'fixture-or-rev-2'
        yield (lambda: None) if waited else None

    def create(target, body, **_):
        sent.append(body)
        return {'id': 'fixture-job', 'status': 'pending', 'usage': {}}

    monkeypatch.setattr(model_concurrency, 'model_call_slot', slot)
    monkeypatch.setattr(video_api, 'start_video', create)
    result = registry.execute_result('generate_video', args)
    allowed = change == 'unchanged'
    assert len(sent) == int(allowed), result
    assert result.code == ('VIDEO_GENERATION_PENDING' if allowed else 'VIDEO_NOT_DISPATCHED'), result
    with usage_store.read(ctx.drive_root) as txn:
        assert txn.attempt(_facts(result)['request_id'])['state'] == ('unresolved' if allowed else 'released')


def test_generation_recovers_the_same_attempt_and_artifact(world, monkeypatch, install):
    registry, ctx, _, _, revisions, _ = world
    calls = []

    def create(target, body, **_):
        calls.append(("POST", body))
        return {"id": "fixture-job", "status": "pending", "usage": {}}

    def poll(target, job, **_):
        calls.append(("GET", job["id"]))
        return {**job, "status": "completed", "content_url": "fixture original locator", "usage": {"cost": 0.34}}

    def download(target, job, **_):
        calls.append(("GET content", job["id"]))
        return _MP4

    monkeypatch.setattr(video_api, "start_video", create)
    monkeypatch.setattr(video_api, "poll_video", poll)
    monkeypatch.setattr(video_api, "download_video", download)
    args = _offer_generation(world)
    assert not calls
    result = registry.execute_result("generate_video", args)
    assert result.code == "VIDEO_GENERATION_PENDING", result
    assert registry.execute_result("generate_video", args).code == "VIDEO_UPLOAD_NOT_APPROVED"
    install.write_text(json.dumps({_GEN: ""}), encoding="utf-8")
    request_id = _facts(result)["request_id"]
    assert _facts(registry.execute_result("recover_video", {}))["attempts"][0]["attempt_id"] == request_id
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(request_id)
        assert row["state"] == "unresolved" and not row.get('physical_failure')
    _assert_sealed(ctx, request_id, calls[0][1])
    revisions[_OR] = "fixture-or-rev-2"
    result = registry.execute_result("recover_video", {"request_id": request_id})
    assert result.code == "VIDEO_RECIPIENT_UNPROVEN" and len(calls) == 1
    revisions[_OR] = "fixture-or-rev-1"
    result = registry.execute_result("recover_video", {"request_id": request_id})
    assert result.code == "OK", result
    assert Path(_facts(result)["video"]["absolute_path"]).read_bytes() == _MP4
    with usage_store.read(ctx.drive_root) as txn:
        assert txn.attempt(request_id)["state"] == "settled"
        assert txn.attempt(request_id)["cost_usd"] == 0.34
        assert txn.attempt(request_id)['provider_job_status'] == 'completed'
        assert not txn.attempt(request_id).get('physical_failure')
    assert [call[0] for call in calls] == ["POST", "GET", "GET content"]
    assert not ctx.pending_events  # retaining a clip is not sending it to the room


def test_lost_create_with_no_job_id_does_not_send_again(world, monkeypatch):
    registry, _, *_ = world
    calls = []

    def lost(*a, **kw):
        calls.append("POST")
        raise video_api.VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "fixture lost reply")

    monkeypatch.setattr(video_api, "start_video", lost)
    result = registry.execute_result("generate_video", _offer_generation(world))
    assert result.code == "VIDEO_OUTCOME_UNKNOWN"
    request_id = _facts(result)["request_id"]
    assert registry.execute_result("recover_video", {"request_id": request_id}).code == "VIDEO_OUTCOME_UNKNOWN"
    assert calls == ["POST"]


def test_gemini_uri_creation_only_recovers_media_by_known_interaction(world, monkeypatch, install):
    install.write_text(json.dumps({_GEN: _GOOGLE + "gemini-omni-1.2-flash"}), encoding="utf-8")
    registry, _, connections, *_ = world
    connections.append(("openai-compatible", "google"))
    calls = []

    def create(target, body, **_):
        calls.append(("POST", body['model']))
        return {"id": "fixture-google-job", "status": "completed", "usage": {}}

    def poll(target, job, **_):
        calls.append(("GET", job["id"]))
        return {**job, "mp4": "received inline"}

    def download(target, job, **_):
        assert job["mp4"] == "received inline"
        return _MP4

    monkeypatch.setattr(video_api, "start_video", create)
    monkeypatch.setattr(video_api, "poll_video", poll)
    monkeypatch.setattr(video_api, "download_video", download)
    result = registry.execute_result("generate_video", _offer_generation(world))
    assert result.code == "OK", result
    facts = _facts(result)
    assert facts["actual_cost_usd"] is None and not facts["cost_final"]
    assert _facts(registry.execute_result("recover_video", {"request_id": facts["request_id"]}))["video"] == facts["video"]
    assert calls == [("POST", "gemini-omni-1.2-flash"), ("GET", "fixture-google-job")]


@pytest.mark.parametrize("name,args", [("inspect_video", {"file_path": "example.mp4", "prompt": "inspect"}),
    ("generate_video", {"prompt": "create"}), ("recover_video", {"request_id": "earlier"})])
def test_network_denial_reaches_registered_tools(world, name, args):
    registry, ctx, *_ = world
    ctx.task_metadata = {"allowed_resources": {"network": False}}
    registry.set_context(ctx)
    result = registry.execute_result(name, args)
    assert result.status == "blocked" and "network" in result.text.lower()


def test_actual_settings_choose_two_independent_routes_and_refuse_substitution(install, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway import settings as api

    monkeypatch.setattr(api, '_start_supervisor_if_needed_for_request', lambda *_a, **_kw: False)
    monkeypatch.setattr(api, '_apply_settings_save_side_effects', lambda *_a, **_kw: None)
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', lambda *_: pytest.fail('unexpected live request'))
    app = Starlette(routes=[Route('/api/settings', api.api_settings_get),
                            Route('/api/settings', api.api_settings_post, methods=['POST'])])
    app.state.drive_root = app.state.repo_dir = install.parent
    client = TestClient(app)
    google = {'kind': 'openai-compatible', 'name': 'google', 'api_key': 'fixture-google-key',
              'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai'}
    team = {'kind': 'openrouter', 'name': 'team', 'api_key': 'fixture-or-key'}
    install.write_text(json.dumps({'OUROBOROS_CONNECTIONS': [google, team, {**team, 'name': 'off', 'enabled': False},
        {**google, 'name': 'unkeyed', 'api_key': ''}], 'OUROBOROS_MODEL_VISION': 'fixture/vision'}), encoding='utf-8')
    pin_safety_model()
    shown = client.get('/api/settings').json()
    assert shown[_READ] == shown[_GEN] == ''
    assert not video_routes.selected_video_route('read', install.parent)
    choices = shown['_meta']['video_model_choices']
    assert 'fixture-' not in json.dumps(choices)
    assert {r['model'] for r in choices['read']} >= {_CHOICES[_READ], _GOOGLE + 'gemini-helium', _OR + 'z-ai/glm-5.4'}
    assert {r['model'] for r in choices['generate']} >= {_CHOICES[_GEN], _GOOGLE + 'gemini-omni-1.2-flash', _OR + 'bytedance/seedance-2.6'}
    for op, rows in choices.items():
        assert {r['model'] for r in rows} == {r.model for r in video_routes.configured_video_routes(op, install.parent)}
        assert all(r['model'].startswith((_OR, _GOOGLE)) for r in rows)
    def save(key, value, view):
        return client.post('/api/settings', json={key: value, 'if_unchanged': {key: view['_meta']['tokens'][key]}})
    assert save(_READ, _CHOICES[_GEN], shown).status_code == 400
    assert save(_GEN, 'openrouter@off::google/veo-3.1', shown).status_code == 400
    for key, value in ((_READ, _GOOGLE + 'gemini-helium'), (_GEN, _CHOICES[_GEN])):
        assert shown['_meta']['effects'][key] == 'next_call'
        response = save(key, value, shown)
        assert response.status_code == 200, response.text
    refreshed = client.get('/api/settings').json()
    assert refreshed['OUROBOROS_MODEL_VISION'] == 'fixture/vision'
    assert refreshed['OUROBOROS_MODEL'] == shown['OUROBOROS_MODEL']
    for op, key in video_routes.VIDEO_MODEL_SETTINGS.items():
        route = video_routes.selected_video_route(op, install.parent)
        assert route and route.model == refreshed[key] and route.identity[3]
    assert save(_READ, '', shown).status_code == 409
    assert save(_READ, '', refreshed).status_code == 200
    assert not video_routes.selected_video_route('read', install.parent)
    assert video_routes.selected_video_route('generate', install.parent).model == _CHOICES[_GEN]


def test_video_refuses_a_store_index_before_reading_media(world):
    from ouroboros.store import is_wal_index

    registry, ctx, *_ = world
    # Even if the bytes look like MP4, a SQLite sibling's index isn't a media source.
    (ctx.workspace_root / 'state.sqlite').write_bytes(b'SQLite format 3\x00')
    index = ctx.workspace_root / 'state.sqlite-shm'
    index.write_bytes(_MP4)
    assert is_wal_index(index)
    result = registry.execute_result('inspect_video', {'file_path': index.name, 'prompt': 'Read this file'})
    assert result.code == 'VIDEO_INPUT_INVALID' and 'Could not read the file' in result.text
    assert not owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)


@pytest.mark.parametrize('kind,state', [('openrouter', 'completed'), ('gemini', 'completed'), ('gemini', 'incomplete')])
def test_original_reaches_only_the_approved_wire(world, install, monkeypatch, kind, state):
    import base64
    registry, ctx, connections, *_ = world
    connections.append(('openai-compatible', 'google'))
    selected = _CHOICES[_READ] if kind == 'openrouter' else _GOOGLE + 'gemini-helium'
    install.write_text(json.dumps({_READ: selected, 'OUROBOROS_MODEL_VISION': ''}), encoding='utf-8')
    seen = []
    gemini_reply = {'status': state, 'steps': [{'type': 'model_output',
        'content': [{'type': 'text', 'text': 'One bird'}]}]}

    def respond(request):
        seen.append((str(request.url), json.loads(request.content)))
        if kind == 'openrouter':
            return httpx.Response(200, json={'choices': [{'message': {'content': 'One bird'}}]})
        return httpx.Response(200, json=gemini_reply)
    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    from ouroboros.artifacts import task_artifact_dir_path
    staged = task_artifact_dir_path(ctx.drive_root, ctx.task_id) / 'attachments' / 'bird.mp4'
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(_MP4)
    args = {'file_path': str(staged), 'prompt': 'How many birds?'}
    first = registry.execute_result('inspect_video', args)
    questions = owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)
    assert len(questions) == 1 and not seen, first
    assert owner_quiz.record_answered(ctx.drive_root, ctx.task_id, quiz_id=next(iter(questions)),
        option_index=0, request_id='approved')['ok']
    ctx._owner_wait_requested = ''
    result = registry.execute_result('inspect_video', args)
    attempt = _facts(result)['request_id']
    assert _facts(result)['model'] == selected, result
    if state == 'completed':
        assert result.code == 'OK' and 'One bird' in result.text
    else:
        from ouroboros.observability import read_blob_ref

        assert result.code == 'VIDEO_RESULT_INVALID' and 'One bird' not in result.text
        with usage_store.read(ctx.drive_root) as txn:
            failure = txn.attempt(attempt)['physical_failure']
        assert failure['stage'] == 'response_body_error'
        assert read_blob_ref(ctx.drive_root, failure['evidence_ref'])['body'] == gemini_reply
    ((url, body),) = seen
    _assert_sealed(ctx, attempt, body)
    assert body['model'] == selected.split('::')[1]
    encoded = base64.b64encode(_MP4).decode()
    if kind == 'openrouter':
        assert url == 'https://openrouter.ai/api/v1/chat/completions'
        assert body['messages'] == [{'role': 'user', 'content': [{'type': 'text', 'text': args['prompt']},
            {'type': 'video_url', 'video_url': {'url': f'data:video/mp4;base64,{encoded}'}}]}]
    else:
        assert url == 'https://generativelanguage.googleapis.com/v1beta/interactions'
        assert body['input'] == [{'type': 'video', 'mime_type': 'video/mp4', 'data': encoded},
                                  {'type': 'text', 'text': args['prompt']}]
        assert body['store'] is False


@pytest.mark.parametrize('bill_stage', ['terminal', 'media'])
def test_exact_receipt_and_local_clip_survive_provider_expiry(world, monkeypatch, bill_stage):
    registry, ctx, connections, *_ = world
    calls = []
    def respond(request):
        calls.append(request.method)
        job = {'id': 'job_55', 'status': 'completed'}
        if len(calls) == 1:
            return httpx.Response(202, json={**job, 'status': 'pending'})
        if len(calls) == 4 and bill_stage == 'media':
            raise httpx.ReadTimeout('first download lost')
        if len(calls) >= 4:
            return httpx.Response(200, content=_MP4, headers={'content-type': 'video/mp4'})
        if len(calls) == 3:
            job['unsigned_urls'] = ['https://openrouter.ai/api/v1/videos/job_55/content?index=0']
        if len(calls) == (2 if bill_stage == 'terminal' else 3):
            job['usage'] = {'cost': 0.25}
        return httpx.Response(200, json=job)
    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    result = registry.execute_result('generate_video', _offer_generation(world))
    assert result.code == 'VIDEO_GENERATION_PENDING', result
    request = {'request_id': _facts(result)['request_id']}
    retrieved = registry.execute_result('recover_video', request)
    if bill_stage == 'media':
        import hashlib
        assert retrieved.code == 'VIDEO_ARTIFACT_UNAVAILABLE', retrieved
        with usage_store.read(ctx.drive_root) as txn:
            evidence = txn.attempt(request['request_id'])['provider_price_receipt']['evidence_ref']
        retrieved = registry.execute_result('recover_video', request)
        assert hashlib.sha256(Path(evidence['path']).read_bytes()).hexdigest() == evidence['sha256']
    assert retrieved.code == 'OK', retrieved
    assert _facts(retrieved)['actual_cost_usd'] == 0.25 and _facts(retrieved)['cost_final']
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(request['request_id'])
        assert row['cost_usd'] == 0.25 and row['provider_reported_cost_only']
    connections.clear()
    again = registry.execute_result('recover_video', request)
    assert again.code == 'OK' and _facts(again) == _facts(retrieved)
    assert calls == ['POST', 'GET', 'GET', 'GET'] + (['GET'] if bill_stage == 'media' else [])


def _assert_sealed(ctx, attempt, body):
    import hashlib
    from ouroboros.context_attempt_reader import read_attempt
    from ouroboros.llm_attempt import _canonical_candidate_bytes
    facts, raw = read_attempt(ctx.drive_root, ctx.task_id, attempt)
    assert facts['body'] == 'redacted_host_candidate' and json.loads(raw)['model'] == body['model']
    assert b'fixture-key' not in raw
    with usage_store.read(ctx.drive_root) as txn:
        assert txn.attempt(attempt)['candidate_raw_sha256'] == hashlib.sha256(_canonical_candidate_bytes(body)).hexdigest()


@pytest.mark.parametrize('case', ['approved', 'changed', 'no_text', 'byok', 'timeout', 'key_change', 'partial', 'http_bill', 'nested_bill', 'warning'])
def test_real_work_binding_and_observed_analysis_bill(install, tmp_path, monkeypatch, case):
    from ouroboros.serving_preferences import set_work_route_choice
    from ouroboros.observability import read_call_payload
    from ouroboros import model_concurrency
    from contextlib import contextmanager
    import base64
    monkeypatch.setattr('ouroboros.safety.check_safety', lambda *a, **kw: (True, ''))
    monkeypatch.setenv('OPENROUTER_API_KEY', 'operator-fixture-key')
    route = 'openrouter::google/gemini-helium'
    install.write_text(json.dumps({_READ: route}), encoding='utf-8')
    repo, workspace = tmp_path / 'repo', tmp_path / 'workspace'
    repo.mkdir()
    workspace.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=install.parent, task_id='video-test',
                      workspace_root=workspace, workspace_mode='external')
    ctx.current_chat_id = 1
    ctx.owner_wait_callback = lambda *_a, **_kw: None
    write_task_result(ctx.drive_root, ctx.task_id, STATUS_RUNNING, chat_id=1)
    registry = ToolRegistry(repo, ctx.drive_root)
    registry.set_context(ctx)
    set_work_route_choice(ctx, 'google/gemini-helium', {'data_collection': 'deny'}, by='owner_words', basis={'text': 'fixture'})
    calls, slots = [], []
    @contextmanager
    def slot(model, local, **kw):
        slots.append((model, local))
        yield None
    monkeypatch.setattr(model_concurrency, 'model_call_slot', slot)
    def respond(request):
        calls.append(json.loads(request.content))
        if case == 'timeout':
            raise httpx.ReadTimeout('no reply')
        if case == 'partial':
            return httpx.Response(200, json={'error': {'code': 502}, 'usage': {'cost': 0, 'prompt_tokens': 0, 'completion_tokens': 0},
                'choices': [{'finish_reason': 'error', 'message': {'content': 'partial'}}]})
        if case in ('http_bill', 'nested_bill'):
            return httpx.Response(502 if case == 'http_bill' else 200,
                json={'error': {'code': 502, 'message': 'private failure', 'usage': {'cost': 0.21}}})
        if case == 'warning':
            return httpx.Response(200, json={'error': {'code': 429}, 'usage': {'cost': 0.28},
                'choices': [{'finish_reason': 'stop', 'message': {'content': 'One bird'}}]})
        bill = {'cost': 0, 'is_byok': True, 'cost_details': {'upstream_inference_cost': 3.647972}} if case == 'byok' else {'cost': 0.28}
        return httpx.Response(200, json={'choices': [] if case == 'no_text' else [{'message': {'content': 'One bird'}}], 'usage': bill})
    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    path = workspace / 'bird.mp4'
    path.write_bytes(_MP4)
    args = {'file_path': 'bird.mp4', 'prompt': 'How  many?\nLook carefully.  '}
    first = registry.execute_result('inspect_video', args)
    questions = owner_quiz.quiz_states(ctx.drive_root, ctx.task_id)
    assert len(questions) == 1 and not calls, first
    quiz = next(iter(questions.values()))
    assert json.dumps(str(path), ensure_ascii=False) in quiz['stake'] and json.dumps(args['prompt']) in quiz['stake']
    assert owner_quiz.record_answered(ctx.drive_root, ctx.task_id, quiz_id=next(iter(questions)), option_index=0,
                                      request_id='approved')['ok']
    ctx._owner_wait_requested = ''
    if case == 'changed':
        set_work_route_choice(ctx, route, {'zdr': True}, by='owner_words', basis={'text': 'fixture'})
    if case == 'key_change':
        monkeypatch.setenv('OPENROUTER_API_KEY', 'rotated-fixture-key')
    result = registry.execute_result('inspect_video', args)
    if case in ('changed', 'key_change'):
        assert not calls and not slots, result
        return
    assert len(slots) == 1 and len(calls) == 1, result
    assert calls[0]['provider']['data_collection'] == 'deny'
    attempt = _facts(result)['request_id']
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(attempt)
    assert row['candidate_manifest_ref']['call_id'] == attempt
    assert row['connection'] == 'default'
    if case == 'warning':
        assert 'One bird' in result.text and not row.get('physical_failure')
    if case == 'partial':
        assert result.code == 'VIDEO_RESULT_INVALID' and not row.get('cost_final') and row.get('cost_usd') is None
        return
    if case in ('http_bill', 'nested_bill'):
        assert result.code != 'OK' and 'private failure' not in result.text
        assert row['cost_final'] and row['cost_usd'] == 0.21, row
        assert row['physical_failure'], row
        return
    if case == 'timeout':
        assert result.code == 'VIDEO_OUTCOME_UNKNOWN' and row['state'] == 'unresolved'
        assert 'no recovery job' in result.text
        return
    assert result.code == ('VIDEO_RESULT_INVALID' if case == 'no_text' else 'OK'), result
    assert row['cost_final'] and row['cost_usd'] == (3.647972 if case == 'byok' else 0.28), row
    path.write_bytes(b'changed later')
    def retained(stage):
        return read_call_payload(ctx.drive_root, task_id=ctx.task_id, call_id=attempt + '_video_' + stage)[1]
    assert retained('request')['body'] == calls[0]
    assert base64.b64encode(_MP4).decode() in json.dumps(retained('request'))
    assert retained('response')['usage']['cost'] == (0 if case == 'byok' else 0.28)


def test_immediate_job_first_bill_arrives_with_media(world, monkeypatch):
    registry, ctx, *_ = world
    calls = []
    def respond(request):
        calls.append(request.method)
        job = {'id': 'job_55', 'status': 'completed'}
        if len(calls) == 1:
            return httpx.Response(200, json=job)
        if len(calls) == 2:
            return httpx.Response(200, json={**job, 'usage': {'cost': 0.47},
                'unsigned_urls': ['https://openrouter.ai/api/v1/videos/job_55/content?index=0']})
        return httpx.Response(200, content=_MP4, headers={'content-type': 'video/mp4'})
    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    result = registry.execute_result('generate_video', _offer_generation(world))
    assert result.code == 'OK' and _facts(result)['actual_cost_usd'] == 0.47, result
    assert calls == ['POST', 'GET', 'GET']


def test_operator_job_survives_unrelated_save_but_not_key_rotation(install, tmp_path, monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'operator-fixture-key')
    monkeypatch.setattr('ouroboros.safety.check_safety', lambda *a, **kw: (True, ''))
    choice = {_GEN: 'openrouter::google/veo-3.1'}
    install.write_text(json.dumps(choice), encoding='utf-8')
    ctx = ToolContext(repo_dir=tmp_path, drive_root=install.parent, task_id='video-env')
    ctx.current_chat_id = 1
    ctx.owner_wait_callback = lambda *_a, **_kw: None
    write_task_result(ctx.drive_root, ctx.task_id, STATUS_RUNNING, chat_id=1)
    registry = ToolRegistry(tmp_path, ctx.drive_root)
    registry.set_context(ctx)
    calls = []
    def respond(request):
        calls.append(request.method)
        return httpx.Response(200, json={'id': 'job_56', 'status': 'pending' if request.method == 'POST' else 'failed'})
    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    prompt = _offer_generation((registry, ctx))
    install.write_text(json.dumps({**choice, 'TOTAL_BUDGET': 101}), encoding='utf-8')
    pending = registry.execute_result('generate_video', prompt)
    assert pending.code == 'VIDEO_GENERATION_PENDING', pending
    request = {'request_id': _facts(pending)['request_id']}
    install.write_text(json.dumps({**choice, 'TOTAL_BUDGET': 1024}), encoding='utf-8')
    monkeypatch.setenv('OPENROUTER_API_KEY', 'changed-operator-fixture-key')
    assert registry.execute_result('recover_video', request).code == 'VIDEO_RECIPIENT_UNPROVEN'
    monkeypatch.setenv('OPENROUTER_API_KEY', 'operator-fixture-key')
    assert registry.execute_result('recover_video', request).code == 'VIDEO_GENERATION_ENDED'
    assert calls == ['POST', 'GET']
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(request['request_id'])
        assert row['provider_job_status'] == 'failed' and row['physical_failure']


@pytest.mark.parametrize('stage,status', [('submission', 'completed'), ('terminal', 'failed'), ('submission', 'pending'),
                                         ('artifact', 'completed')])
def test_generation_custody_gap_does_not_discard_a_terminal_bill(world, monkeypatch, stage, status):
    from ouroboros.tools import video_tools
    registry, ctx, *_ = world
    calls = []
    retain = video_tools._retain

    def lose_receipt(context, attempt, model, key, payload):
        if key == stage:
            raise OSError('private storage failure')
        return retain(context, attempt, model, key, payload)

    def respond(request):
        calls.append(request.method)
        if stage == 'terminal' and request.method == 'POST':
            return httpx.Response(202, json={'id': 'job_1', 'status': 'pending'})
        if request.url.path.endswith('/content'):
            return httpx.Response(200, content=_MP4, headers={'content-type': 'video/mp4'})
        return httpx.Response(200, json={'id': 'job_1', 'status': status, 'usage': {'cost': 0.41},
            'unsigned_urls': ['https://openrouter.ai/api/v1/videos/job_1/content?index=0']})

    monkeypatch.setattr(video_tools, '_retain', lose_receipt)
    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    args = _offer_generation(world)
    result = registry.execute_result('generate_video', args)
    request = {'request_id': _facts(result)['request_id']}
    if stage == 'terminal':
        result = registry.execute_result('recover_video', request)
    assert _facts(result)['response_custody_errors'] == [f'{stage}: OSError'], result
    assert 'private storage' not in result.text and 'Do not generate again' in result.text
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(request['request_id'])
    assert row['provider_job_status'] == status
    if status == 'pending':
        assert result.code == 'VIDEO_OUTCOME_UNKNOWN' and row['state'] == 'unresolved'
        assert not row.get('cost_final') and row.get('cost_usd') is None
        assert registry.execute_result('recover_video', request).code == 'VIDEO_OUTCOME_UNKNOWN'
    else:
        assert row['state'] == 'settled' and row['cost_final'] and row['cost_usd'] == 0.41
        assert result.code == ('OK' if status == 'completed' else 'VIDEO_GENERATION_ENDED')
        if status == 'completed':
            from ouroboros.artifacts import registered_task_artifact
            clip = _facts(result)['video']
            assert Path(clip['absolute_path']).read_bytes() == _MP4
            assert registered_task_artifact(ctx.drive_root, ctx.task_id, clip['path'], strict=True)['sha256'] == clip['sha256']
    assert registry.execute_result('generate_video', args).code == 'VIDEO_UPLOAD_NOT_APPROVED'
    assert calls.count('POST') == 1


@pytest.mark.parametrize('abandoned', [False, True])
def test_local_clip_repairs_the_original_attempt_without_credentials(world, monkeypatch, abandoned):
    from ouroboros.tools import video_tools
    registry, ctx, connections, *_ = world
    reservations, calls = [], []
    settle = video_tools.usage.settle_attempt

    def lose_settlement(reservation, *args, **kwargs):
        reservations.append(reservation)
        raise OSError('transient ledger failure')

    def respond(request):
        calls.append(request.method)
        if request.method == 'POST':
            return httpx.Response(200, json={'id': 'job_2', 'status': 'completed', 'usage': {'cost': 0.37},
                'unsigned_urls': ['https://openrouter.ai/api/v1/videos/job_2/content?index=0']})
        return httpx.Response(200, content=_MP4, headers={'content-type': 'video/mp4'})

    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(video_tools.usage, 'settle_attempt', lose_settlement)
    result = registry.execute_result('generate_video', _offer_generation(world))
    assert result.code == 'OK' and not _facts(result)['cost_final'], result
    reservation, = reservations
    attempt = reservation.attempt_id
    with usage_store.read(ctx.drive_root) as txn:
        assert txn.attempt(attempt)['state'] == 'unresolved'
    if abandoned:
        video_tools.usage.terminalize_abandoned_attempt(reservation, reason='owner_task_terminal')
    connections.clear()
    monkeypatch.setattr(video_tools, 'resolve_video_route', lambda *a, **kw: pytest.fail('must not need a live credential'))
    monkeypatch.setattr(video_tools.usage, 'settle_attempt', settle)
    recovered = registry.execute_result('recover_video', {'request_id': attempt})
    assert recovered.code == 'OK' and _facts(recovered)['video'] == _facts(result)['video']
    assert _facts(recovered)['actual_cost_usd'] == 0.37 and _facts(recovered)['cost_final']
    monkeypatch.setattr(video_tools, '_retained_job', lambda *a, **kw: pytest.fail('settled local read reopened a receipt'))
    assert _facts(registry.execute_result('recover_video', {'request_id': attempt})) == _facts(recovered)
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(attempt)
        assert row['state'] == 'settled' and row['settle_reason'] == 'late_receipt'
        assert row['provider_job_status'] == 'completed' and row['cost_usd'] == 0.37
    assert calls == ['POST', 'GET']


@pytest.mark.parametrize('queued', [False, True])
def test_original_generation_failure_is_private_and_reconstructible(world, install, monkeypatch, queued):
    from ouroboros.observability import read_blob_ref, read_call_payload
    registry, ctx, connections, *_ = world
    connections.append(('openai-compatible', 'google'))
    install.write_text(json.dumps({_GEN: _GOOGLE + 'gemini-omni-1.2-flash'}), encoding='utf-8')
    original = {'id': 'job_3', 'status': 'incomplete', 'error': {'message': 'private failure'},
                'usage': {'total_input_tokens': 123, 'other': 'private meter'},
                'urls': ['https://example.test/private'], 'mp4': 'not a validated locator'}
    pending = {'id': 'job_3', 'status': 'in_progress', 'extra': 'private receipt'}
    calls = []

    def respond(request):
        calls.append(request.method)
        return httpx.Response(200, json=pending if queued and request.method == 'POST' else original)

    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    result = registry.execute_result('generate_video', _offer_generation(world))
    attempt = _facts(result)['request_id']
    if queued:
        result = registry.execute_result('recover_video', {'request_id': attempt})
    assert result.code == 'VIDEO_GENERATION_ENDED' and _facts(result)['job_state'] == 'failed', result
    assert 'private' not in result.text and 'incomplete' not in result.text
    for stage, source in [('submission', pending), ('terminal', original)] if queued else [('submission', original)]:
        manifest, payload, _ = read_call_payload(ctx.drive_root, task_id=ctx.task_id, call_id=attempt + '_video_' + stage)
        assert manifest['full_payload_custody'] == 'private_unredacted_cas' and payload == source
    with usage_store.read(ctx.drive_root) as txn:
        row = txn.attempt(attempt)
        assert row['provider_job_status'] == 'failed' and row['prompt_tokens'] == 123
        assert 'private failure' not in json.dumps(row) and 'private meter' not in json.dumps(row)
        evidence = read_blob_ref(ctx.drive_root, row['physical_failure']['evidence_ref'])
        assert evidence['body'] == original and evidence['attempt_id'] == attempt
    connections.clear()
    assert registry.execute_result('recover_video', {'request_id': attempt}).code == 'VIDEO_GENERATION_ENDED'
    assert calls == (['POST', 'GET'] if queued else ['POST'])


def test_recovery_revalidates_the_private_envelope_before_using_a_locator(world, monkeypatch):
    from ouroboros.observability import read_call_payload
    registry, ctx, *_ = world
    base = 'https://openrouter.ai/api/v1/videos/job_4'
    # The operational key is host-owned. A wire field with that name must never pick the index.
    original = {'id': 'job_4', 'status': 'completed', 'content_url': base + '/content?index=99',
                'unsigned_urls': ['https://example.test/private'], 'usage': {'cost': 0.21, 'extra': 'private'}}
    calls = []

    def respond(request):
        calls.append((request.method, str(request.url)))
        if request.method == 'POST':
            return httpx.Response(200, json=original)
        if len(calls) == 2:
            return httpx.Response(503, json={'error': {'message': 'private media failure'}})
        if str(request.url) == base:
            return httpx.Response(200, json={**original, 'unsigned_urls': [base + '/content?index=0']})
        return httpx.Response(200, content=_MP4, headers={'content-type': 'video/mp4'})

    monkeypatch.setattr(video_api, '_client', lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)))
    result = registry.execute_result('generate_video', _offer_generation(world))
    attempt = _facts(result)['request_id']
    assert result.code == 'VIDEO_ARTIFACT_UNAVAILABLE' and 'private' not in result.text
    assert read_call_payload(ctx.drive_root, task_id=ctx.task_id, call_id=attempt + '_video_submission')[1] == original
    recovered = registry.execute_result('recover_video', {'request_id': attempt})
    assert recovered.code == 'OK' and 'private' not in recovered.text and 'index=' not in recovered.text
    assert calls == [('POST', base.rsplit('/', 1)[0]), ('GET', base), ('GET', base), ('GET', base + '/content?index=0')]
