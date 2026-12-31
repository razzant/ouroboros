"""generate_video and recover_video against the task's own ledger, receipts and artifact files.

Invariant: one order sends at most one create, on the route it was placed on; every later read is a GET of that
job on its original account; a terminal outcome and a bill are recorded once, and a kept clip is answered from
the task's own records. Only the provider is synthetic (httpx MockTransport); no socket opens.
"""

import base64
import dataclasses
import errno
import uuid
from pathlib import Path

import httpx
import pytest

from ouroboros import obligations, owner_pause, usage_accounting, video_order_receipts as receipts
from ouroboros._usage_response import BYOK_COST_BASIS
from ouroboros.artifacts import registered_task_artifact, store_task_artifact_bytes
from ouroboros.gateways import video_api
from ouroboros.llm_attempt import PhysicalDispatchInterrupted
from ouroboros.tools import video_tools
from ouroboros.video_routes import VideoRoute
from tests._video_fixture import (
    ARGS as _ARGS, MP4, OR as _OR, Provider as _Provider, context as _context, done as _done,
    facts as _facts, job as _job, offline as offline, openrouter as _openrouter, row as _row,
)

_GEMINI = "https://generativelanguage.googleapis.com/v1beta"
_GOOGLE = "openai-compatible@google::gemini-omni-1.2-flash"


@pytest.fixture
def world(tmp_path):
    return _context(tmp_path)


def _gemini_route(monkeypatch, recipient="fixture-google-witness"):
    target = {"provider": "openai-compatible", "connection": "google", "base_url": _GEMINI + "/openai",
              "api_key": "fixture-key", "video_backend": "gemini", "dispatch_account": "fixture-google-rev-1"}
    witness = {"recipient": recipient}
    monkeypatch.setattr(video_tools, "resolve_video_route", lambda model, *_args, **_kwargs: VideoRoute(
        _GOOGLE, "gemini-omni-1.2-flash", "gemini", dict(target), witness["recipient"], {}) if model == _GOOGLE else None)
    return witness


def _interaction(status="completed", **part):
    return {"id": "interaction_1", "status": status, "usage": {"total_input_tokens": 12, "total_tokens": 912},
            "steps": [{"type": "model_output", "content": [{"type": "video", "mime_type": "video/mp4", **part}]}]}


def test_zero_wait_sends_one_create_and_returns_its_id_without_reading(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch)
    result = registry.execute_result("generate_video", _ARGS)
    assert result.code == "VIDEO_GENERATION_PENDING", result.text
    attempt = _facts(result)["request_id"]
    assert result.meta["video_attempt_id"] == attempt and result.meta["artifact_registered"] is False
    assert provider.requests == [("POST", "/api/v1/videos")]
    assert _row(ctx.drive_root, attempt)["state"] == "unresolved"
    # The receipt that proves the account and the exact body was kept before the create.
    from ouroboros.observability import read_call_payload
    request = read_call_payload(ctx.drive_root, task_id=ctx.task_id, call_id=f"{attempt}_video_request")[1]
    assert request["body"]["prompt"] == _ARGS["prompt"] and request["backend"] == "openrouter"


def test_generate_waits_in_its_call_and_keeps_the_clip_with_its_final_bill(world, monkeypatch):
    registry, ctx = world
    monkeypatch.setattr(video_tools, "_PAUSES", (0.01,))
    # The status reply omits polling_url: every read stays on the locator the create returned.
    provider = _openrouter(monkeypatch, _job(), _done(cost=0.25))
    result = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    assert result.code == "OK", result.text
    facts = _facts(result)
    assert (facts["actual_cost_usd"], facts["cost_final"], result.meta["artifact_registered"]) == (0.25, True, True)
    assert Path(facts["video"]["absolute_path"]).read_bytes() == MP4 and facts["video"]["path"].endswith(".mp4")
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                                 ("GET", "/api/v1/videos/job_1"), ("GET", "/api/v1/videos/job_1/content?index=0")]
    row = _row(ctx.drive_root, facts["request_id"])
    assert (row["state"], row["provider_job_status"], row["cost_usd"]) == ("settled", "completed", 0.25)
    assert not ctx.pending_events  # keeping a clip is not sending it


def test_recovery_collects_by_get_then_replays_the_kept_clip_offline(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch)
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    collected = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert collected.code == "OK", collected.text
    facts = _facts(collected)
    assert facts["request_id"] == collected.meta["video_attempt_id"] == attempt and facts["cost_final"]
    sent = list(provider.requests)
    assert sent == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                    ("GET", "/api/v1/videos/job_1/content?index=0")]
    for args in ({"request_id": attempt}, {"request_id": attempt, "refresh_price": True}):
        again = registry.execute_result("recover_video", args)
        assert again.code == "OK" and _facts(again)["video"] == facts["video"]
    assert provider.requests == sent and len(usage_accounting.read_usage_records(ctx.drive_root)) == 1


@pytest.mark.parametrize("arrives_during_download", [False, True])
@pytest.mark.parametrize("foreign_bytes", [b"unrelated artifact", MP4], ids=["different-bytes", "same-bytes"])
def test_a_foreign_immutable_artifact_cannot_become_a_take(world, monkeypatch, arrives_during_download, foreign_bytes):
    registry, ctx = world
    provider = _openrouter(monkeypatch)
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    name = video_tools._clip_name(attempt)
    captures = []

    def keep_other_artifact(_request=None):
        store_task_artifact_bytes(ctx.drive_root, ctx.task_id, name, foreign_bytes)
        captures.append(registered_task_artifact(ctx.drive_root, ctx.task_id, name, strict=True))
        return MP4

    if arrives_during_download:
        provider.script[("GET", "/api/v1/videos/job_1/content?index=0")] = [keep_other_artifact]
    else:
        keep_other_artifact()
    result = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert result.code == "VIDEO_ARTIFACT_UNAVAILABLE" and not result.meta["artifact_registered"], result.text
    assert "video" not in _facts(result)
    record = registered_task_artifact(ctx.drive_root, ctx.task_id, name, strict=True)
    assert record == captures[0] and record["kind"] == "task_artifact" and record["immutable"] is True
    assert Path(record["path"]).read_bytes() == foreign_bytes
    if arrives_during_download:
        assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                                     ("GET", "/api/v1/videos/job_1/content?index=0")]
        assert _row(ctx.drive_root, attempt)["cost_usd"] == 0.41
    else:
        assert provider.requests == [("POST", "/api/v1/videos")]
        assert _row(ctx.drive_root, attempt)["state"] == "unresolved"


def test_a_route_change_at_the_send_holds_the_create(world, monkeypatch):
    registry, ctx = world
    provider, real, seen = _openrouter(monkeypatch), video_tools.resolve_video_route, []

    def rotated_at_send(model, root, **kwargs):  # order, receipt, then the send's own check
        seen.append(kwargs)
        route = real(model, root, **kwargs)
        return dataclasses.replace(route, recipient="another-key") if len(seen) == 3 else route

    monkeypatch.setattr(video_tools, "resolve_video_route", rotated_at_send)
    result = registry.execute_result("generate_video", _ARGS)
    assert result.code == "VIDEO_NOT_DISPATCHED" and provider.requests == [], result.text
    assert _row(ctx.drive_root, _facts(result)["request_id"])["state"] == "released"


def test_key_rotation_refuses_recovery_until_the_original_key_returns(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch, _job(status="failed", usage={"cost": 0.05, "is_byok": False}))
    request = {"request_id": _facts(registry.execute_result("generate_video", _ARGS))["request_id"]}
    monkeypatch.setenv("OPENROUTER_API_KEY", "rotated-secret")
    assert registry.execute_result("recover_video", request).code == "VIDEO_RECIPIENT_UNPROVEN"
    assert provider.requests == [("POST", "/api/v1/videos")]  # never read with another account
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-secret")
    ended = registry.execute_result("recover_video", request)
    assert ended.code == "VIDEO_GENERATION_ENDED" and _facts(ended)["actual_cost_usd"] == 0.05, ended.text
    row = _row(ctx.drive_root, request["request_id"])
    assert (row["state"], row["provider_job_status"]) == ("settled", "failed")
    assert registry.execute_result("recover_video", request).code == "VIDEO_GENERATION_ENDED"  # from its record
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1")]


def test_a_key_changed_mid_order_stops_the_next_read_of_its_job(world, monkeypatch):
    registry, ctx = world
    monkeypatch.setattr(video_tools, "_PAUSES", (0.01,))

    def rotating(answer):  # the account's key is replaced while this exchange is in flight
        def respond(_request):
            monkeypatch.setenv("OPENROUTER_API_KEY", "rotated-secret")
            return answer
        return respond

    provider = _openrouter(monkeypatch, rotating(_done(cost=0.41)),
                           create=rotating(_job(polling_url=f"{_OR}/videos/job_1")))
    held = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    assert held.code == "VIDEO_RECIPIENT_UNPROVEN" and provider.requests == [("POST", "/api/v1/videos")], held.text
    attempt = _facts(held)["request_id"]
    assert held.meta["video_attempt_id"] == attempt and _row(ctx.drive_root, attempt)["state"] == "unresolved"
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-secret")  # back, then replaced again during the status read
    read = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert read.code == "VIDEO_RECIPIENT_UNPROVEN", read.text
    assert (_facts(read)["actual_cost_usd"], _facts(read)["cost_final"]) == (0.41, True)  # the bill it brought stays
    assert provider.requests[1:] == [("GET", "/api/v1/videos/job_1")]  # the clip is not fetched with another key
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-secret")
    collected = registry.execute_result("recover_video", {"request_id": attempt})
    assert collected.code == "OK" and _facts(collected)["actual_cost_usd"] == 0.41, collected.text
    assert provider.requests[2:] == [("GET", "/api/v1/videos/job_1/content?index=0")]  # its state is not read again


def test_a_lost_create_without_a_job_id_stays_unknown_and_is_never_sent_again(world, monkeypatch):
    registry, ctx = world
    creates = []

    def lost(*_args, **_kwargs):
        creates.append(1)
        raise video_api.VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "fixture reply lost")

    monkeypatch.setattr(video_api, "start_video", lost)
    result = registry.execute_result("generate_video", _ARGS)
    assert result.code == "VIDEO_OUTCOME_UNKNOWN", result.text
    attempt = _facts(result)["request_id"]
    assert _row(ctx.drive_root, attempt)["state"] == "unresolved"
    later = registry.execute_result("recover_video", {"request_id": attempt})
    assert later.code == "VIDEO_OUTCOME_UNKNOWN" and "no provider job ID" in later.text
    assert creates == [1]


@pytest.mark.parametrize("raised, number, code, state, named", [
    (httpx.ConnectError, errno.ECONNREFUSED, "VIDEO_NOT_DISPATCHED", "released", "ECONNREFUSED"),
    (httpx.ReadError, errno.ECONNRESET, "VIDEO_OUTCOME_UNKNOWN", "unresolved", "ECONNRESET"),
    (httpx.ReadTimeout, None, "VIDEO_OUTCOME_UNKNOWN", "unresolved", None),  # the client's own measure: no code
])
def test_a_create_the_network_ended_keeps_its_symbol_alone(world, monkeypatch, raised, number, code, state, named):
    """The public error drops its cause; the row still names the socket's error, and none of its words or address."""
    registry, ctx = world
    provider = _openrouter(monkeypatch)

    def ended(request):
        raise raised("fixture words", request=request) from (OSError(number, "fixture words") if number else None)

    provider.script[("POST", "/api/v1/videos")] = [ended]
    result = registry.execute_result("generate_video", _ARGS)
    assert result.code == code, result.text
    row = _row(ctx.drive_root, _facts(result)["request_id"])
    assert (row["state"], row.get("network_error")) == (state, named) and "fixture words" not in str(row)
    assert provider.requests == [("POST", "/api/v1/videos")]


class _CutBody(httpx.SyncByteStream):
    def __iter__(self):
        yield b'{"error": '
        raise httpx.ReadError("fixture words") from OSError(errno.ECONNRESET, "fixture words")


@pytest.mark.parametrize("status", [403, 502])
def test_a_refusal_whose_body_the_network_cut_keeps_both_its_status_and_the_symbol(world, monkeypatch, status):
    registry, ctx = world
    provider = _openrouter(monkeypatch)
    provider.script[("POST", "/api/v1/videos")] = [httpx.Response(status, stream=_CutBody())]
    result = registry.execute_result("generate_video", _ARGS)
    assert result.code == "VIDEO_OUTCOME_UNKNOWN" and f"HTTP {status}" in result.text, result.text
    row = _row(ctx.drive_root, _facts(result)["request_id"])
    assert (row["state"], row["physical_failure"]["provider_status_code"]) == ("unresolved", status)
    assert row["network_error"] == "ECONNRESET" and "fixture words" not in str(row)


@pytest.mark.parametrize("inline", [True, False])
def test_a_gemini_file_only_reply_is_read_again_by_its_interaction(world, monkeypatch, inline):
    registry, _ = world
    _gemini_route(monkeypatch)
    script = {("POST", "/v1beta/interactions"): [_interaction(uri="files/abc123")],
              # Inline when the same interaction is read again; otherwise the first reply's verified file stays.
              ("GET", "/v1beta/interactions/interaction_1"): [
                  _interaction(data=base64.b64encode(MP4).decode()) if inline else _job("interaction_1", "completed")],
              ("GET", "/v1beta/files/abc123"): [{"name": "files/abc123", "state": "ACTIVE", "mimeType": "video/mp4",
                                                 "sizeBytes": str(len(MP4))}],
              ("GET", "/v1beta/files/abc123:download?alt=media"): [MP4]}
    provider = _Provider(monkeypatch, script)
    result = registry.execute_result("generate_video", {**_ARGS, "model": _GOOGLE})
    assert result.code == "OK", result.text
    facts = _facts(result)
    assert facts["actual_cost_usd"] is None and not facts["cost_final"]  # tokens alone are not a video price
    assert Path(facts["video"]["absolute_path"]).read_bytes() == MP4
    files = [] if inline else [("GET", "/v1beta/files/abc123"), ("GET", "/v1beta/files/abc123:download?alt=media")]
    assert provider.requests == [("POST", "/v1beta/interactions"), ("GET", "/v1beta/interactions/interaction_1"), *files]
    assert _facts(registry.execute_result("recover_video", {"request_id": facts["request_id"]}))["video"] == facts["video"]
    assert len(provider.requests) == 2 + len(files)


def test_gemini_key_change_during_metadata_read_prevents_content_get(world, monkeypatch):
    registry, _ = world
    witness = _gemini_route(monkeypatch)

    def rotate(_request):
        witness["recipient"] = "replaced"
        return {"name": "files/clip", "state": "ACTIVE"}

    provider = _Provider(monkeypatch, {
        ("POST", "/v1beta/interactions"): [_interaction(uri="files/clip")],
        ("GET", "/v1beta/interactions/interaction_1"): [_interaction(uri="files/clip")],
        ("GET", "/v1beta/files/clip"): [rotate]})
    held = registry.execute_result("generate_video", {**_ARGS, "model": _GOOGLE})
    assert held.code == "VIDEO_RECIPIENT_UNPROVEN" and len(provider.requests) == 3, held.text


def test_a_gemini_file_still_processing_is_reported_with_its_state(world, monkeypatch):
    registry, _ = world
    _gemini_route(monkeypatch)
    provider = _Provider(monkeypatch, {
        ("POST", "/v1beta/interactions"): [_interaction(uri="files/clip")],
        ("GET", "/v1beta/interactions/interaction_1"): [_interaction(uri="files/clip")],
        ("GET", "/v1beta/files/clip"): [{"name": "files/clip", "state": "PROCESSING", "mimeType": "video/mp4"}]})
    result = registry.execute_result("generate_video", {**_ARGS, "model": _GOOGLE})
    assert result.code == "VIDEO_DOWNLOAD_FAILED" and _facts(result)["file_state"] == "PROCESSING", result.text
    assert "the provider reports the file as PROCESSING" in result.text
    assert ("GET", "/v1beta/files/clip:download?alt=media") not in provider.requests  # nothing fetched before ACTIVE


def test_a_clip_that_came_inline_is_kept_without_another_request(world, monkeypatch):
    registry, _ = world
    witness, real = _gemini_route(monkeypatch), video_api.start_video

    def render_spends_the_call(*args, **kwargs):  # the create used this call's time, and the key changed meanwhile
        job = real(*args, **kwargs)
        monkeypatch.setattr(video_tools._Clock, "left", lambda self, keep=0: 0.0)
        witness["recipient"] = "another-key"
        return job

    monkeypatch.setattr(video_api, "start_video", render_spends_the_call)
    provider = _Provider(monkeypatch, {
        ("POST", "/v1beta/interactions"): [_interaction(data=base64.b64encode(MP4).decode())]})
    result = registry.execute_result("generate_video", {**_ARGS, "model": _GOOGLE})
    assert result.code == "OK" and provider.requests == [("POST", "/v1beta/interactions")], result.text
    assert Path(_facts(result)["video"]["absolute_path"]).read_bytes() == MP4
    again = registry.execute_result("recover_video", {"request_id": _facts(result)["request_id"], "refresh_price": True})
    assert again.code == "OK" and "refresh_price" not in again.text  # Gemini reports no video price to ask for
    assert len(provider.requests) == 1


def test_the_first_recorded_terminal_reply_is_the_outcome_for_every_reader(world, monkeypatch):
    registry, ctx = world
    order = []

    def another_reader_records_first(_request):  # while this reader's GET is in flight
        earlier = video_api._job("openrouter", _OR, _job(status="expired", polling_url=f"{_OR}/videos/job_1",
                                                         usage={"cost": 0.02, "is_byok": False}))
        stage, notes = f"obs_{uuid.uuid4().hex}", []
        ref = video_tools._keep(ctx, order[0], _ARGS["model"], stage, "openrouter", earlier, notes)
        won = video_tools._claim(ctx, order[0], _ARGS["model"], "terminal", "openrouter", (earlier, stage, ref), notes)
        assert won[0] is earlier and won[1] == "terminal" and won[2]  # kept itself at the order's outcome record
        return _done(cost=0.3)

    provider = _openrouter(monkeypatch, another_reader_records_first)
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    order.append(attempt)
    ended = registry.execute_result("recover_video", {"request_id": attempt})
    assert ended.code == "VIDEO_GENERATION_ENDED" and _facts(ended)["job_status"] == "expired", ended.text
    row = _row(ctx.drive_root, attempt)
    assert (row["state"], row["provider_job_status"], row["cost_usd"]) == ("settled", "expired", 0.02)
    assert registry.execute_result("recover_video", {"request_id": attempt}).code == "VIDEO_GENERATION_ENDED"
    assert provider.requests.count(("GET", "/api/v1/videos/job_1")) == 1


@pytest.mark.parametrize("lost,status,code", [
    ("request", None, "VIDEO_NOT_DISPATCHED"),  # no create without its account receipt
    ("submission", None, "VIDEO_OUTCOME_UNKNOWN"),  # accepted, but no later call could read it
    ("obs", "completed", "OK"), ("obs", "failed", "VIDEO_GENERATION_ENDED")])
def test_a_reply_lost_to_storage_never_discards_its_terminal_bill(world, monkeypatch, lost, status, code):
    registry, ctx = world
    retain = video_tools._retain

    def lose(context, attempt, model, stage, payload):
        if stage.partition("_")[0] == lost:
            raise OSError("private storage failure")
        return retain(context, attempt, model, stage, payload)

    monkeypatch.setattr(video_tools, "_retain", lose)
    if lost == "obs":  # the order's outcome and bill records are lost too: only the reply in hand remains
        monkeypatch.setattr(receipts, "write_blob", lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("private storage failure")))
    monkeypatch.setattr(video_tools, "_PAUSES", (0.01,))
    terminal = _done(cost=0.41) if status == "completed" else _job(status="failed", usage={"cost": 0.41, "is_byok": False})
    provider = _openrouter(monkeypatch, terminal)
    result = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 0 if lost == "submission" else 60})
    assert result.code == code and "private storage" not in result.text, result.text
    row = _row(ctx.drive_root, _facts(result)["request_id"])
    assert provider.requests.count(("POST", "/api/v1/videos")) == (0 if lost == "request" else 1)
    if lost == "request":
        assert row["state"] == "released"
        assert "could not be prepared" in result.text and "Nothing was sent or charged" in result.text
    elif status:
        assert (row["state"], row["cost_usd"], row["cost_final"]) == ("settled", 0.41, True)
        assert any("could not be kept" in note for note in _facts(result)["notes"])


def test_refresh_price_reads_a_late_bill_for_a_clip_already_kept(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch, _done(cost=None), _done(cost=0.5))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    first = registry.execute_result("recover_video", {"request_id": attempt})
    assert first.code == "OK" and _facts(first)["actual_cost_usd"] is None and not _facts(first)["cost_final"]
    assert _facts(registry.execute_result("recover_video", {"request_id": attempt}))["video"] == _facts(first)["video"]
    sent = len(provider.requests)
    priced = registry.execute_result("recover_video", {"request_id": attempt, "refresh_price": True})
    assert priced.code == "OK" and (_facts(priced)["actual_cost_usd"], _facts(priced)["cost_final"]) == (0.5, True)
    assert _facts(priced)["video"] == _facts(first)["video"]
    assert provider.requests[sent:] == [("GET", "/api/v1/videos/job_1")]  # the bill only; the clip is not fetched
    row = _row(ctx.drive_root, attempt)
    assert (row["cost_usd"], row["cost_final"]) == (0.5, True)


@pytest.mark.parametrize("abandoned", [False, True])
def test_a_kept_clip_settles_its_open_order_offline(world, monkeypatch, abandoned):
    registry, ctx = world
    provider = _openrouter(monkeypatch, create=_done("job_1", cost=0.37, polling_url=f"{_OR}/videos/job_1"))
    settle, reservations = usage_accounting.settle_attempt, []

    def ledger_down(reservation, *_args, **_kwargs):
        reservations.append(reservation)
        raise OSError("transient ledger failure")

    monkeypatch.setattr(usage_accounting, "settle_attempt", ledger_down)
    result = registry.execute_result("generate_video", _ARGS)
    assert result.code == "OK" and not _facts(result)["cost_final"], result.text
    attempt = reservations[0].attempt_id
    assert _row(ctx.drive_root, attempt)["state"] == "unresolved"
    if abandoned:
        usage_accounting.terminalize_abandoned_attempt(reservations[0], reason="owner_task_terminal")
    monkeypatch.setattr(usage_accounting, "settle_attempt", settle)
    monkeypatch.setattr(video_tools, "resolve_video_route", lambda *_a, **_k: pytest.fail("needs no live account"))
    recovered = registry.execute_result("recover_video", {"request_id": attempt})
    assert recovered.code == "OK" and _facts(recovered)["video"] == _facts(result)["video"], recovered.text
    assert (_facts(recovered)["actual_cost_usd"], _facts(recovered)["cost_final"]) == (0.37, True)
    row = _row(ctx.drive_root, attempt)
    assert (row["state"], row["provider_job_status"], row["cost_usd"]) == ("settled", "completed", 0.37)
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1/content?index=0")]


@pytest.mark.parametrize("backend,status,after", [
    ("openrouter", "completed", [("GET", "/api/v1/videos/job_1/content?index=0")]),
    ("gemini", "completed", [("GET", "/v1beta/interactions/interaction_1")]),  # for its clip: the reply kept none
    ("gemini", "failed", [])])
def test_a_create_that_ended_the_take_is_recovered_from_its_kept_receipt(world, monkeypatch, backend, status, after):
    registry, ctx = world
    clip = {"data": base64.b64encode(MP4).decode()}
    if backend == "openrouter":
        args, provider = _ARGS, _openrouter(monkeypatch, create=_done(cost=0.37, polling_url=f"{_OR}/videos/job_1"))
    else:
        _gemini_route(monkeypatch)
        args = {**_ARGS, "model": _GOOGLE}
        provider = _Provider(monkeypatch, {
            ("POST", "/v1beta/interactions"): [_interaction(status, **(clip if status == "completed" else {}))],
            ("GET", "/v1beta/interactions/interaction_1"): [_interaction(**clip)]})
    finish, died = video_tools._finish, []

    def worker_dies(_ctx, _route, attempt, *_args, **_kwargs):  # the ledger settled the create; nothing else is recorded
        died.append(attempt)
        raise RuntimeError("worker died")

    monkeypatch.setattr(video_tools, "_finish", worker_dies)
    with pytest.raises(RuntimeError):
        video_tools._generate_video(ctx, **args)
    monkeypatch.setattr(video_tools, "_finish", finish)
    sent = len(provider.requests)
    recovered = registry.execute_result("recover_video", {"request_id": died[0]})
    assert recovered.code == ("OK" if status == "completed" else "VIDEO_GENERATION_ENDED"), recovered.text
    assert provider.requests[sent:] == after  # never a status read to learn what the kept receipt already says
    facts, row = _facts(recovered), _row(ctx.drive_root, died[0])
    assert (row["state"], row["provider_job_status"]) == ("settled", status)
    if backend == "openrouter":
        assert (facts["actual_cost_usd"], facts["cost_final"], row["cost_usd"]) == (0.37, True, 0.37)
    if status == "completed":
        assert Path(facts["video"]["absolute_path"]).read_bytes() == MP4


def test_listing_reads_the_ledger_only_and_pages_within_the_task(world, monkeypatch, tmp_path):
    registry, ctx = world
    _Provider(monkeypatch, {("POST", "/api/v1/videos"): [_job(polling_url=f"{_OR}/videos/job_1")]})
    ids = [_facts(registry.execute_result("generate_video", _ARGS))["request_id"] for _ in range(2)]
    other_registry, _ = _context(tmp_path, "other-task")
    foreign = _facts(other_registry.execute_result("generate_video", _ARGS))["request_id"]
    monkeypatch.setattr(video_tools, "_PAGE", 1)
    monkeypatch.setattr(video_api, "_client", lambda _timeout: pytest.fail("a listing sends nothing"))
    first = _facts(registry.execute_result("recover_video", {}))
    assert [row["attempt_id"] for row in first["attempts"]] == [ids[1]] and first["has_more"]
    assert first["attempts"][0]["ledger_state"] == "unresolved" and "empty_means" in first
    second = _facts(registry.execute_result("recover_video", {"after_request_id": first["next_after_request_id"]}))
    assert [row["attempt_id"] for row in second["attempts"]] == [ids[0]] and not second["next_after_request_id"]
    assert registry.execute_result("recover_video", {"after_request_id": foreign}).code == "TOOL_ARG_ERROR"
    assert registry.execute_result("recover_video", {"request_id": foreign}).code == "TOOL_ARG_ERROR"


def test_the_calling_invocation_is_published_only_from_the_orders_own_receipt(world, monkeypatch):
    registry, ctx = world
    origin = uuid.uuid4().hex
    monkeypatch.setattr("ouroboros.tool_call_log.current_args_source", lambda: {
        "args_source_status": "ready", "args_source_ref": {"call_id": f"tool_dispatch_{origin}"}})
    _openrouter(monkeypatch)
    pending = registry.execute_result("generate_video", _ARGS)
    assert "video_origin_invocation_id" not in pending.meta
    attempt = _facts(pending)["request_id"]
    collected = registry.execute_result("recover_video", {"request_id": attempt})
    assert collected.code == "OK" and collected.meta["video_origin_invocation_id"] == origin
    # A clip whose request receipt cannot be read is still the take, without that correlation.
    monkeypatch.setattr(video_tools, "_read", lambda *_args: (_ for _ in ()).throw(OSError("receipt unreadable")))
    offline = registry.execute_result("recover_video", {"request_id": attempt})
    assert offline.code == "OK" and "video_origin_invocation_id" not in offline.meta


def test_controls_end_the_wait_or_hold_the_send(world, monkeypatch):
    registry, ctx = world
    provider, control = _openrouter(monkeypatch), {"reason": ""}

    def caller_controls(_source):  # owner_pause's admission at each of the tool's effect boundaries
        if control["reason"]:
            raise PhysicalDispatchInterrupted(control["reason"])

    monkeypatch.setattr(owner_pause, "admit_tool_dispatch", caller_controls)
    real = video_api.start_video

    def create(*args, **kwargs):
        job = real(*args, **kwargs)
        control["reason"] = "execution_deadline"  # this call's own bound ends while the job runs
        return job

    monkeypatch.setattr(video_api, "start_video", create)
    pending = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 240})
    assert pending.code == "VIDEO_GENERATION_PENDING" and provider.requests == [("POST", "/api/v1/videos")]
    control["reason"] = "cancelled"  # a task control at the send is the caller's, and nothing is sent
    with pytest.raises(PhysicalDispatchInterrupted) as held:
        video_tools._generate_video(ctx, **_ARGS)
    assert held.value.control_reason == "cancelled"
    assert len(provider.requests) == 1
    states = sorted(row["state"] for row in usage_accounting.read_usage_records(ctx.drive_root))
    assert states == ["released", "unresolved"]


def test_a_gemini_create_needs_time_for_its_render(world, monkeypatch):
    registry, ctx = world
    _gemini_route(monkeypatch)
    monkeypatch.setattr(video_tools._Clock, "left", lambda self, keep=0: 30.0)
    monkeypatch.setattr(video_api, "_client", lambda _timeout: pytest.fail("nothing may be sent"))
    assert registry.execute_result("generate_video", {**_ARGS, "model": _GOOGLE}).code == "VIDEO_NOT_DISPATCHED"
    assert usage_accounting.read_usage_records(ctx.drive_root) == []


@pytest.mark.parametrize("usage,established,cost,invalid", [
    ({"cost": 0.2}, False, 0.2, False), ({"cost": 0.2, "is_byok": False}, False, 0.2, False),
    ({"cost": 0.02, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.18}}, False, 0.2, False),
    ({"cost": 0.02, "is_byok": True}, False, None, False),  # a BYOK fee without its upstream share is not the bill
    ({"cost": 0.02, "is_byok": True, "cost_details": {"upstream_inference_cost": None}}, False, None, False),
    ({"cost": 0.02, "is_byok": True, "cost_details": {"upstream_inference_cost": "0.18"}}, False, None, True),
    ({"cost": 0.2, "cost_details": {"upstream_inference_cost": "n/a"}}, False, 0.2, False),  # retail: no share added
    # The job's marker as its earlier replies set it: a reply that omits it is still that job's reply.
    ({"cost": 0.02}, True, None, False),
    ({"cost": 0.02, "cost_details": {"upstream_inference_cost": 0.18}}, True, 0.2, False),
    ({"cost": 0.02, "is_byok": False}, True, None, True), ({"cost": 0.2}, None, None, True),
    ({"cost": 0.02, "is_byok": "yes"}, False, None, True), ({"cost": "0.2"}, False, None, True),
    ({}, False, None, False),
    # Degraded evidence (no create receipt kept or seen): retail needs the reply's own word.
    ({"cost": 0.2}, receipts.UNPROVEN, None, True), ({"cost": 0.2, "is_byok": False}, receipts.UNPROVEN, 0.2, False),
    ({"cost": 0.02, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.18}}, receipts.UNPROVEN, 0.2, False),
    ({}, receipts.UNPROVEN, None, False)])
def test_one_reading_of_an_openrouter_bill(usage, established, cost, invalid):
    job = video_api._job("openrouter", _OR, _job(status="completed", usage=usage))
    counters, observed, final = video_tools._counters("openrouter", job, established)
    assert observed == pytest.approx(cost) if cost is not None else observed is None
    assert final is (cost is not None) and counters.get("cost_invalid", False) is invalid
    # A complete BYOK bill (gateway fee with its upstream share) carries the shared reader's basis to the ledger.
    byok = usage.get("is_byok", established) is True
    assert counters.get("cost_basis") == (BYOK_COST_BASIS if byok and final else None)
    gemini = video_api._job("gemini", _GEMINI, {**_interaction(), "usage": {"total_tokens": 9, "cost": 1}})
    assert video_tools._counters("gemini", gemini) == ({"total_tokens": 9}, None, False)


@pytest.mark.parametrize("stated_by", ["create", "interim", "terminal", "create-unrecorded", "interim-unrecorded"])
def test_a_job_that_stated_byok_never_reads_a_later_fee_as_its_whole_bill(world, monkeypatch, stated_by):
    registry, ctx = world
    monkeypatch.setattr(video_tools, "_PAUSES", (0.01,))
    write, byok = receipts.write_call_manifest, {"is_byok": True}

    def lose_marker(*args, **kwargs):  # the marker's own record is never written; a kept reply still states it
        if stated_by.endswith("unrecorded") and kwargs["call_id"].endswith("_video_byok"):
            raise OSError("fixture: marker record lost")
        return write(*args, **kwargs)

    monkeypatch.setattr(receipts, "write_call_manifest", lose_marker)
    create = _job(polling_url=f"{_OR}/videos/job_1", **({"usage": byok} if stated_by.startswith("create") else {}))
    fee = _done(cost=None, usage={"cost": 0.02, **(byok if stated_by == "terminal" else {})})
    whole = {"cost": 0.02, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.18}}
    provider = _openrouter(monkeypatch, *([_job(usage=byok)] if stated_by.startswith("interim") else []), fee,
                           _done(cost=0.02), _done(cost=None, usage=whole), create=create)
    result = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    assert result.code == "OK", result.text
    attempt = _facts(result)["request_id"]
    # Later replies of the same job omit the marker: the gateway fee alone is never read as the whole bill.
    refreshed = [registry.execute_result("recover_video", {"request_id": attempt, "refresh_price": True})
                 for _ in range(2)]
    assert [(_facts(read)["actual_cost_usd"], _facts(read)["cost_final"]) for read in (result, refreshed[0])] == [
        (None, False), (None, False)]
    assert _facts(refreshed[1])["actual_cost_usd"] == pytest.approx(0.2) and _facts(refreshed[1])["cost_final"]
    row = _row(ctx.drive_root, attempt)
    assert row["provider_price_receipt"]["cost_basis"] == BYOK_COST_BASIS
    assert provider.requests.count(("GET", "/api/v1/videos/job_1/content?index=0")) == 1
    if stated_by.endswith("unrecorded"):
        assert video_tools._read(ctx, attempt, "byok", _ARGS["model"]) is None
        assert video_tools._observation(ctx, attempt, "byok_reply", _ARGS["model"])[0]["usage"]["is_byok"] is True


@pytest.mark.parametrize("ledger", ["kept", "lost", "lost_and_worker_exited"])
def test_a_byok_marker_neither_record_kept_survives_the_process(world, monkeypatch, ledger):
    registry, ctx = world
    model, write = _ARGS["model"], receipts.write_call_manifest

    def lose_witness(*args, **kwargs):
        if kwargs["call_id"].endswith(("_video_byok", "_video_byok_reply")):
            raise OSError("fixture: billing observation lost")
        return write(*args, **kwargs)

    monkeypatch.setattr(receipts, "write_call_manifest", lose_witness)
    if ledger != "kept":  # the ledger row's evidence write fails too: only this process holds the marker
        monkeypatch.setattr(receipts, "mark_mode", lambda *_args: False)
    rests = iter([True])  # the call reads the job once, then its wait ends
    monkeypatch.setattr(video_tools, "_rest", lambda _ctx, _pause: next(rests, False))
    fee = _done(cost=None, usage={"cost": 0.02})
    provider = _openrouter(monkeypatch, _job(usage={"is_byok": True}), fee, fee)
    result = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    attempt = _facts(result)["request_id"]
    row = _row(ctx.drive_root, attempt)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1")]
    if ledger == "kept":  # the marker is the row's own revision-checked evidence; polling may go on
        assert result.code == "VIDEO_GENERATION_PENDING", result.text
        assert row["provider_receipt_binding"]["is_byok"] is True
        monkeypatch.setattr(video_tools, "_HELD", type(video_tools._HELD)())  # the next recovery is another process
    else:
        assert result.code == "VIDEO_OUTCOME_UNKNOWN" and "billing mode could not be saved" in result.text
        assert "is_byok" not in row["provider_receipt_binding"]
    if ledger == "lost_and_worker_exited":
        monkeypatch.setattr(video_tools, "_HELD", type(video_tools._HELD)())
    # The next recovery reads the job again (a GET, never a create); its fee is never read as the whole bill.
    collected = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert collected.code == "OK" and (_facts(collected)["actual_cost_usd"], _facts(collected)["cost_final"]) == (
        None, False), collected.text
    if ledger == "lost":  # the held marker rode on the outcome record: a later process reads BYOK too
        assert video_tools._read(ctx, attempt, "terminal", model)[0]["is_byok"] is True
        monkeypatch.setattr(video_tools, "_HELD", type(video_tools._HELD)())
    assert receipts.mode(ctx.drive_root, ctx.task_id, attempt, model, "openrouter") == (
        receipts.UNPROVEN if ledger == "lost_and_worker_exited" else True)
    again = registry.execute_result("recover_video", {"request_id": attempt, "refresh_price": True})
    assert again.code == "OK" and (_facts(again)["actual_cost_usd"], _facts(again)["cost_final"]) == (None, False)
    assert provider.requests.count(("POST", "/api/v1/videos")) == 1


def test_a_bill_whose_ledger_write_was_cut_off_lands_offline_from_its_first_kept_reply(world, monkeypatch):
    registry, ctx = world
    byok = _job(status="completed", unsigned_urls=[f"{_OR}/videos/job_1/content?index=0"],
                usage={"cost": 0.05, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.45}})
    provider = _openrouter(monkeypatch, _done(cost=None), byok)
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    kept = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert kept.code == "OK" and _facts(kept)["actual_cost_usd"] is None, kept.text
    apply = usage_accounting.apply_provider_price_receipt

    def cut_off(*_args, **_kwargs):  # the late bill arrives and is kept, but its ledger write dies
        raise OSError("fixture: ledger write interrupted")

    monkeypatch.setattr(usage_accounting, "apply_provider_price_receipt", cut_off)
    late = registry.execute_result("recover_video", {"request_id": attempt, "refresh_price": True})
    assert late.code == "OK" and not _facts(late)["cost_final"], late.text
    monkeypatch.setattr(usage_accounting, "apply_provider_price_receipt", apply)
    sent = list(provider.requests)
    # An ordinary recovery beside the kept clip records that same bill from its first kept reply, asking nothing.
    landed = registry.execute_result("recover_video", {"request_id": attempt})
    assert landed.code == "OK" and (_facts(landed)["actual_cost_usd"], _facts(landed)["cost_final"]) == (0.5, True)
    assert _facts(landed)["video"] == _facts(kept)["video"] and provider.requests == sent
    row = _row(ctx.drive_root, attempt)
    assert (row["cost_usd"], row["cost_final"], row["settle_reason"]) == (0.5, True, "late_receipt")
    assert row["provider_price_receipt"]["cost_basis"] == BYOK_COST_BASIS
    pointer = video_tools._pointed(ctx, attempt, _ARGS["model"], "bill")
    assert row["provider_price_receipt"]["evidence_ref"] == pointer[2]


def test_a_receipt_that_ended_the_take_stays_its_outcome_against_a_later_reply(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch, _job(status="expired", polling_url=f"{_OR}/videos/job_1", usage={"cost": 0.02, "is_byok": False}),
                           create=_done(cost=None, polling_url=f"{_OR}/videos/job_1"))
    died = []

    def worker_dies(_ctx, _route, attempt, *_args, **_kwargs):  # the create ended the take; no terminal record yet
        died.append(attempt)
        raise RuntimeError("worker died")

    with monkeypatch.context() as patch:
        patch.setattr(video_tools, "_finish", worker_dies)
        with pytest.raises(RuntimeError):
            video_tools._generate_video(ctx, **_ARGS)
    sent = len(provider.requests)
    recovered = registry.execute_result("recover_video", {"request_id": died[0], "refresh_price": True})
    assert recovered.code == "OK", recovered.text  # the kept receipt's completion stands over the later "expired"
    assert provider.requests[sent:] == [("GET", "/api/v1/videos/job_1"), ("GET", "/api/v1/videos/job_1/content?index=0")]
    row = _row(ctx.drive_root, died[0])
    assert (row["provider_job_status"], row["cost_usd"], row["cost_final"]) == ("completed", None, False)
    facts = _facts(recovered)
    assert facts["job_status"] == "completed" and Path(facts["video"]["absolute_path"]).read_bytes() == MP4
    # The contradicting reply claimed neither the order's outcome record nor its bill record.
    assert video_tools._pointed(ctx, died[0], _ARGS["model"], "terminal")[0]["status"] == "completed"
    assert video_tools._pointed(ctx, died[0], _ARGS["model"], "bill") is None


def test_a_terminal_poll_alone_recovers_the_file_when_the_create_receipt_was_lost(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch, _done(cost=0.41))
    content = ("GET", "/api/v1/videos/job_1/content?index=0")
    provider.script[content] = [MP4[:24], MP4]  # first download was truncated
    retain = video_tools._retain

    def lose_submission(context, attempt, model, stage, payload):
        if stage == "submission":
            raise OSError("fixture: create receipt lost")
        return retain(context, attempt, model, stage, payload)

    monkeypatch.setattr(video_tools, "_retain", lose_submission)
    monkeypatch.setattr(video_tools, "_PAUSES", (0.01,))
    result = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    attempt = _facts(result)["request_id"]
    assert result.code == "VIDEO_DOWNLOAD_FAILED" and video_tools._clip(ctx, attempt) is None
    assert _row(ctx.drive_root, attempt)["cost_usd"] == 0.41
    assert video_tools._observation(ctx, attempt, "submission", _ARGS["model"]) is None
    recovered = registry.execute_result("recover_video", {"request_id": attempt})
    assert recovered.code == "OK" and Path(_facts(recovered)["video"]["absolute_path"]).read_bytes() == MP4
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"), content, content]


def test_download_connect_failure_does_not_make_the_order_unsent(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch, create=_done(cost=0.41))
    content = ("GET", "/api/v1/videos/job_1/content?index=0")

    def disconnected(request):
        raise httpx.ConnectError("fixture: offline", request=request)

    provider.script[content] = [disconnected, MP4]
    result = registry.execute_result("generate_video", _ARGS)
    attempt = _facts(result)["request_id"]
    assert result.code == "VIDEO_DOWNLOAD_FAILED" and _row(ctx.drive_root, attempt)["cost_usd"] == 0.41
    recovered = registry.execute_result("recover_video", {"request_id": attempt})
    assert recovered.code == "OK" and _facts(recovered)["actual_cost_usd"] == 0.41
    assert provider.requests == [("POST", "/api/v1/videos"), content, content]


def test_a_price_receipt_also_identifies_the_terminal_reply_if_its_first_pointer_failed(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch, _job(status="completed"), _done(cost=0.42))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    write = receipts.write_call_manifest

    def fail_terminal(*args, **kwargs):
        if kwargs["call_id"].endswith("_video_terminal"):
            raise OSError("fixture: first pointer failed")
        return write(*args, **kwargs)

    def fail_price(*args, **kwargs):
        raise OSError("fixture: settlement interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(receipts, "write_call_manifest", fail_terminal)
        patch.setattr(usage_accounting, "apply_provider_price_receipt", fail_price)
        kept = registry.execute_result("recover_video", {"request_id": attempt})
    assert kept.code == "OK" and not _facts(kept)["cost_final"]
    assert video_tools._pointed(ctx, attempt, _ARGS["model"], "terminal") is None
    assert video_tools._pointed(ctx, attempt, _ARGS["model"], "bill")
    sent = list(provider.requests)
    recovered = registry.execute_result("recover_video", {"request_id": attempt})
    assert _facts(recovered)["actual_cost_usd"] == 0.42 and _facts(recovered)["cost_final"]
    assert provider.requests == sent


@pytest.mark.parametrize("late", [None, _done(cost=0.5), _job(status="expired", usage={"cost": 0.02})],
                         ids=["first-read", "refreshed", "contradicting"])
def test_a_priced_reply_read_before_its_reader_died_is_recorded_without_another_read(world, monkeypatch, late):
    registry, ctx = world
    provider = _openrouter(monkeypatch, *([_done(cost=None), late] if late else [_done(cost=0.41)]))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    if late:  # the outcome and its clip were kept first, without a bill yet
        first = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
        assert first.code == "OK" and _facts(first)["actual_cost_usd"] is None, first.text
    sent = len(provider.requests)
    with monkeypatch.context() as patch:  # the reader dies once its reply is kept, before it touches the ledger
        patch.setattr(video_tools, "_safe_row", lambda *_args: (_ for _ in ()).throw(RuntimeError("worker died")))
        with pytest.raises(RuntimeError):
            video_tools._recover_video(ctx, request_id=attempt, refresh_price=bool(late), wait_sec=0)
    assert provider.requests[sent:] == [("GET", "/api/v1/videos/job_1")]
    recovered = registry.execute_result("recover_video", {"request_id": attempt})
    assert recovered.code == "OK" and _facts(recovered)["job_status"] == "completed", recovered.text
    # The kept reply is recorded from this task's records: its state and its bill are not asked for again.
    content = ("GET", "/api/v1/videos/job_1/content?index=0")
    assert provider.requests[sent + 1:] == ([] if late else [content])
    row, bill = _row(ctx.drive_root, attempt), video_tools._pointed(ctx, attempt, _ARGS["model"], "bill")
    if late and late["status"] == "expired":  # a reply contradicting the kept outcome claims nothing
        assert bill is None and (row["cost_usd"], row["cost_final"]) == (None, False)
    elif late is None:
        terminal = video_tools._pointed(ctx, attempt, _ARGS["model"], "terminal")
        assert bill is None and terminal[0]["id"] == "job_1"
        assert (row["cost_usd"], row["cost_final"]) == (0.41, True)
    else:
        assert bill[0]["id"] == "job_1" and (row["cost_usd"], row["cost_final"]) == (0.5, True)


@pytest.mark.parametrize("first_read", ["pending", "http_error", "route_changed", "stopped", "no_storage"])
def test_a_receipt_kept_once_storage_returns_lets_a_later_call_collect(world, monkeypatch, first_read):
    registry, ctx = world
    retain, failures = video_tools._retain, {"left": 2}

    def flaky(context, attempt, model, stage, payload):  # the create's receipt and its first retry fail to keep
        if stage == "submission" and (failures["left"] or first_read == "no_storage"):
            failures["left"] -= 1
            raise OSError("fixture: storage busy")
        return retain(context, attempt, model, stage, payload)

    monkeypatch.setattr(video_tools, "_retain", flaky)
    pauses = iter([True, False])
    monkeypatch.setattr(video_tools, "_rest", lambda *_: next(pauses))
    poll = _job(polling_url=f"{_OR}/videos/job_1") if first_read == "pending" else httpx.Response(503, json={})
    provider = _openrouter(monkeypatch, poll)
    with monkeypatch.context() as patch:
        if first_read in ("stopped", "route_changed"):
            def interrupt(*_):
                if first_read == "stopped":
                    raise PhysicalDispatchInterrupted("owner_pause")
                raise video_tools._Drift()
            patch.setattr(video_tools, "_guard", interrupt)
        args = {**_ARGS, "wait_sec": 1}
        if first_read == "stopped":
            with pytest.raises(PhysicalDispatchInterrupted):
                video_tools._generate_video(ctx, **args)
            (order,) = usage_accounting.read_usage_records(ctx.drive_root)
            attempt = order["attempt_id"]
        else:
            pending = registry.execute_result("generate_video", args)
            attempt = _facts(pending)["request_id"]
            assert pending.code == {"pending": "VIDEO_GENERATION_PENDING", "route_changed": "VIDEO_RECIPIENT_UNPROVEN"
                                    }.get(first_read, "VIDEO_OUTCOME_UNKNOWN"), pending.text
            if first_read == "no_storage":
                assert _facts(pending)["collectible"] is False and "receipt could not be kept" in pending.text
                assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1")]
                return
    assert failures["left"] == 0 and video_tools._observation(ctx, attempt, "submission", _ARGS["model"])
    provider.script[("GET", "/api/v1/videos/job_1")] = [_done(cost=0.41)]
    collected = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert collected.code == "OK" and _facts(collected)["actual_cost_usd"] == 0.41, collected.text
    assert provider.requests.count(("POST", "/api/v1/videos")) == 1


@pytest.mark.parametrize("locator", [None, f"{_OR}/videos/job_2", "https://elsewhere.example/videos/job_1"])
def test_an_openrouter_job_without_its_status_address_is_uncollectible(world, monkeypatch, locator):
    registry, ctx = world
    provider = _openrouter(monkeypatch, create=_job(**({"polling_url": locator} if locator else {})))
    result = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    assert result.code == "VIDEO_OUTCOME_UNKNOWN" and _facts(result)["collectible"] is False, result.text
    assert provider.requests == [("POST", "/api/v1/videos")]  # never read, never resent
    later = registry.execute_result("recover_video", {"request_id": _facts(result)["request_id"]})
    assert later.code == "VIDEO_OUTCOME_UNKNOWN" and _facts(later)["collectible"] is False, later.text
    assert provider.requests == [("POST", "/api/v1/videos")]


@pytest.mark.parametrize("status,body,proven", [
    (400, {"error": {"code": 400, "message": "fixture: unsupported duration"}}, True),
    (400, {"error": {"code": 400}, "usage": {"cost": 0}}, True),
    (408, {"error": {"code": 408, "message": "fixture: timed out"}}, False),  # the order may have been made
    (400, {"id": "job_9", "status": "pending", "error": {"code": 400}, "usage": {"cost": 0}}, False),
    (400, {"id": "job_9", "status": "pending", "error": {"code": 400}}, False)])  # a refusal that names a job
def test_only_the_ledgers_proven_refusal_is_marked_and_read_again(world, monkeypatch, status, body, proven):
    registry, ctx = world
    provider = _Provider(monkeypatch, {("POST", "/api/v1/videos"): [lambda _request: httpx.Response(status, json=body)]})
    result = registry.execute_result("generate_video", _ARGS)
    attempt = _facts(result)["request_id"]
    row = _row(ctx.drive_root, attempt)
    if proven:
        assert result.code == "VIDEO_PROVIDER_REJECTED" and result.meta["video_create_rejected"] is True, result.text
        assert (row["state"], row["cost_usd"], row["cost_final"]) == ("settled", 0.0, True)
        assert row["settle_reason"] == "video_create_rejected"
    else:
        assert result.code == "VIDEO_OUTCOME_UNKNOWN" and "video_create_rejected" not in result.meta, result.text
        assert "no confirmed job receipt" in result.text and "job_9" not in result.text
        assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")
    later = registry.execute_result("recover_video", {"request_id": attempt})
    assert later.code == result.code and later.meta.get("video_create_rejected") is (True if proven else None)
    assert provider.requests == [("POST", "/api/v1/videos")]  # the record answers; nothing is asked or resent


def test_first_addressed_create_failure_alone_restores_refusal_and_price(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch, create=httpx.Response(400, json={"error": {"code": 400}}))
    publish = receipts.publish
    wrote = []

    class Interrupted(BaseException):
        pass

    def stop_after_first(root, task, attempt, model, kind, payload, notes):
        publish(root, task, attempt, model, kind, payload, notes)
        wrote.append(kind)
        raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(receipts, "publish", stop_after_first)
        with pytest.raises(Interrupted):
            video_tools._generate_video(ctx, **_ARGS)
    (attempt,) = usage_accounting.read_usage_records(ctx.drive_root)
    assert wrote == ["create_failure"] and not attempt.get("physical_failure")
    later = registry.execute_result("recover_video", {"request_id": attempt["attempt_id"]})
    assert later.code == "VIDEO_PROVIDER_REJECTED" and later.meta["video_create_rejected"], later.text
    assert (_facts(later)["actual_cost_usd"], _facts(later)["cost_final"]) == (0, True)
    assert provider.requests == [("POST", "/api/v1/videos")]


@pytest.mark.parametrize("status,code", [(400, "VIDEO_PROVIDER_REJECTED"), (429, "VIDEO_RATE_LIMITED")])
@pytest.mark.parametrize("answered", [True, False], ids=["answered", "call-stopped"])
def test_a_gemini_refusal_reads_the_same_on_recovery_with_its_price_unknown(world, monkeypatch, status, code, answered):
    registry, ctx = world
    _gemini_route(monkeypatch)
    refusal = {"error": {"code": status, "message": "fixture: refused"}}
    provider = _Provider(monkeypatch, {
        ("POST", "/v1beta/interactions"): [lambda _request: httpx.Response(status, json=refusal)]})
    args = {**_ARGS, "model": _GOOGLE}
    if answered:
        result = registry.execute_result("generate_video", args)
        assert result.code == code and "video_create_rejected" not in result.meta, result.text
    else:  # the refusal came back after this call stopped answering: it was kept where it arrived
        with monkeypatch.context() as patch:
            patch.setattr(video_tools, "_create_failed", lambda *_args: (_ for _ in ()).throw(RuntimeError("stopped")))
            with pytest.raises(RuntimeError):
                video_tools._generate_video(ctx, **args)
    (row,) = usage_accounting.read_usage_records(ctx.drive_root)
    assert row.get("cost_usd") is None and not row.get("cost_final") and row.get("settle_reason") != "video_create_rejected"
    assert video_tools._read(ctx, row["attempt_id"], "refusal", _GOOGLE)[0]["code"] == code
    later = registry.execute_result("recover_video", {"request_id": row["attempt_id"]})
    assert later.code == code and "video_create_rejected" not in later.meta, later.text
    assert "Nothing was resent" in later.text and "never zero" in later.text  # a refusal is not priced at $0 here
    assert (_facts(later)["actual_cost_usd"], _facts(later)["cost_final"]) == (None, False)
    assert provider.requests == [("POST", "/v1beta/interactions")]


@pytest.mark.parametrize("when", ["before_send", "during_create"])
def test_a_live_calls_end_holds_an_unsent_create_and_leaves_a_sent_one_recoverable(world, monkeypatch, when):
    registry, ctx = world
    ended, retain, real = {"reason": None}, video_tools._retain, video_api.start_video

    def end_after_receipt(context, attempt, model, stage, payload):  # the call ends once its order is prepared
        kept = retain(context, attempt, model, stage, payload)
        if stage == "request":
            ended["reason"] = "the call's end"
        return kept

    def end_during_create(*args, **kwargs):
        job = real(*args, **kwargs)
        ended["reason"] = "the call's end"
        return job

    if when == "before_send":
        monkeypatch.setattr(video_tools, "_retain", end_after_receipt)
    else:
        monkeypatch.setattr(video_api, "start_video", end_during_create)
    provider = _openrouter(monkeypatch)
    with owner_pause.call_end_reader(registry._ctx, lambda: ended["reason"]):  # as a live call's batch binds it
        with pytest.raises(PhysicalDispatchInterrupted) as stopped:
            registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    assert stopped.value.control_reason == "the call's end"
    (row,) = usage_accounting.read_usage_records(ctx.drive_root)
    if when == "before_send":
        assert provider.requests == [] and row["state"] == "released"
        return
    assert provider.requests == [("POST", "/api/v1/videos")] and row["state"] == "unresolved"
    collected = registry.execute_result("recover_video", {"request_id": row["attempt_id"], "wait_sec": 0})
    assert collected.code == "OK" and _facts(collected)["cost_final"], collected.text


def test_the_first_kept_price_of_an_outcome_is_its_bill_for_every_reader(world, monkeypatch):
    registry, ctx = world
    model, order = _ARGS["model"], []

    def another_reader_prices_first(_request):  # while this reader's GET is in flight
        earlier = video_api._job("openrouter", _OR, _done(cost=0.3, polling_url=f"{_OR}/videos/job_1"))
        won = video_tools._claim(ctx, order[0], model, "terminal", "openrouter", (earlier, "", None), [])
        assert won[0] is earlier and won[1] == "terminal" and won[2]
        return _done(cost=0.5)  # the same outcome, priced differently

    provider = _openrouter(monkeypatch, another_reader_prices_first)
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    order.append(attempt)
    collected = registry.execute_result("recover_video", {"request_id": attempt})
    assert collected.code == "OK" and (_facts(collected)["actual_cost_usd"], _facts(collected)["cost_final"]) == (
        0.3, True), collected.text
    row, terminal = _row(ctx.drive_root, attempt), video_tools._pointed(ctx, attempt, model, "terminal")
    assert (row["cost_usd"], row["cost_final"]) == (0.3, True)
    assert video_tools._counters("openrouter", terminal[0])[1] == 0.3  # the first kept price, never the later one
    assert video_tools._pointed(ctx, attempt, model, "bill") is None  # a priced kept outcome is its own bill
    assert provider.requests.count(("GET", "/api/v1/videos/job_1")) == 1


def test_an_explicit_retail_bill_outlives_a_lost_create_receipt(world, monkeypatch):
    registry, ctx = world
    model, retain, settle = _ARGS["model"], video_tools._retain, usage_accounting.settle_attempt

    def lose_submission(context, attempt, model, stage, payload):
        if stage == "submission":
            raise OSError("fixture: create receipt lost")
        return retain(context, attempt, model, stage, payload)

    def ledger_down(*_args, **_kwargs):
        raise OSError("fixture: ledger write interrupted")

    def priced_while_the_ledger_is_down(_request):  # after the create's own accounting
        monkeypatch.setattr(usage_accounting, "settle_attempt", ledger_down)
        return _done(cost=0.41)

    monkeypatch.setattr(video_tools, "_retain", lose_submission)
    monkeypatch.setattr(video_tools, "_PAUSES", (0.01,))
    provider = _openrouter(monkeypatch, priced_while_the_ledger_is_down)
    result = registry.execute_result("generate_video", {**_ARGS, "wait_sec": 60})
    attempt = _facts(result)["request_id"]
    assert result.code == "OK" and _row(ctx.drive_root, attempt)["state"] == "unresolved", result.text
    # The terminal reply, rather than an assumption about the earlier create, establishes retail pricing.
    assert video_tools._pointed(ctx, attempt, model, "terminal")[0]["usage"]["is_byok"] is False
    monkeypatch.setattr(usage_accounting, "settle_attempt", settle)
    monkeypatch.setattr(video_tools, "_HELD", type(video_tools._HELD)())  # as another process sees it
    settled = receipts.reconcile(ctx.drive_root, _row(ctx.drive_root, attempt))
    assert (settled["state"], settled["cost_usd"], settled["cost_final"]) == ("settled", 0.41, True)
    assert provider.requests.count(("POST", "/api/v1/videos")) == 1
    # With neither the receipt nor a reader's word, retail is unproven and a bare amount is not a bill.
    unseen = uuid.uuid4().hex
    assert receipts.mode(ctx.drive_root, ctx.task_id, unseen, model, "openrouter") == receipts.UNPROVEN


@pytest.mark.parametrize("reader", ["reconcile", "recover"])
def test_a_contradicting_outcome_record_claims_nothing_but_the_ledgers_bill_still_lands(world, monkeypatch, reader):
    registry, ctx = world
    model = _ARGS["model"]
    provider = _openrouter(monkeypatch, create=_done(cost=None, polling_url=f"{_OR}/videos/job_1"))
    died = []

    def worker_dies(_ctx, _route, attempt, *_args, **_kwargs):  # the ledger settled the create, unpriced
        died.append(attempt)
        raise RuntimeError("worker died")

    with monkeypatch.context() as patch:
        patch.setattr(video_tools, "_finish", worker_dies)
        with pytest.raises(RuntimeError):
            video_tools._generate_video(ctx, **_ARGS)
    attempt = died[0]
    row = _row(ctx.drive_root, attempt)
    assert (row["state"], row["provider_job_status"], row.get("cost_final")) == ("settled", "completed", False)
    # Racing readers kept a contradicting outcome first and then a bill of the outcome the ledger settled.
    expired = video_api._job("openrouter", _OR, _job(status="expired", usage={"cost": 0.02, "is_byok": False}))
    priced = video_api._job("openrouter", _OR, _done(cost=0.5))
    assert video_tools._claim(ctx, attempt, model, "terminal", "openrouter", (expired, "", None), [])[2]
    assert video_tools._claim(ctx, attempt, model, "bill", "openrouter", (priced, "", None), [])[2]
    sent = len(provider.requests)
    if reader == "reconcile":
        landed = receipts.reconcile(ctx.drive_root, row)
        assert provider.requests[sent:] == []
    else:
        recovered = registry.execute_result("recover_video", {"request_id": attempt})
        assert recovered.code == "OK" and _facts(recovered)["job_status"] == "completed", recovered.text
        assert Path(_facts(recovered)["video"]["absolute_path"]).read_bytes() == MP4
        # The kept bill names the file: no status read is needed to find or price it.
        assert provider.requests[sent:] == [("GET", "/api/v1/videos/job_1/content?index=0")]
        landed = _row(ctx.drive_root, attempt)
    assert (landed["provider_job_status"], landed["cost_usd"], landed["cost_final"]) == ("completed", 0.5, True)
    assert video_tools._pointed(ctx, attempt, model, "terminal")[0]["status"] == "expired"  # left as it was kept


def test_reconcile_reads_only_the_rows_own_kept_records(world, monkeypatch):
    registry, ctx = world
    model = _ARGS["model"]
    provider = _openrouter(monkeypatch)
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    row = _row(ctx.drive_root, attempt)
    assert receipts.reconcile(ctx.drive_root, row) == row  # nothing terminal kept: unchanged
    foreign = {**row, "task_id": "another-task"}
    assert receipts.reconcile(ctx.drive_root, foreign) is foreign  # not this row's identity
    assert receipts.reconcile(ctx.drive_root, {"attempt_id": "missing"}) == {"attempt_id": "missing"}
    done = video_api._job("openrouter", _OR, _done(cost=0.41))
    assert video_tools._claim(ctx, attempt, model, "terminal", "openrouter", (done, "", None), [])[2]
    with monkeypatch.context() as patch:  # an unreadable record raises, so the debt stays owed
        patch.setattr(receipts, "read_call_payload", lambda *_a, **_k: (_ for _ in ()).throw(OSError("unreadable")))
        with pytest.raises(OSError):
            receipts.reconcile(ctx.drive_root, row)
    older = {**row, "revision": row["revision"] - 1}  # a newer revision than the one supplied is not written
    assert receipts.reconcile(ctx.drive_root, older) == row and _row(ctx.drive_root, attempt)["state"] == "unresolved"
    settled = receipts.reconcile(ctx.drive_root, row)
    assert (settled["state"], settled["provider_job_status"], settled["cost_usd"], settled["cost_final"]) == (
        "settled", "completed", 0.41, True)
    assert video_tools._pointed(ctx, attempt, model, "bill") is None  # the kept outcome settles as it is
    assert receipts.reconcile(ctx.drive_root, settled) == settled  # a final bill: nothing more to record
    assert provider.requests == [("POST", "/api/v1/videos")]


def test_a_settled_takes_late_bill_is_owed_before_it_is_kept(world, monkeypatch):
    registry, ctx = world
    model = _ARGS["model"]
    from ouroboros.terminal_cost_reconciliation import VIDEO_PRICE_RECOVERY_SET

    provider = _openrouter(monkeypatch, _done(cost=None), _done(cost=0.5))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    first = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert first.code == "OK" and not _facts(first)["cost_final"], first.text
    real, owed = obligations.add, []

    def add(root, name, identity, facts=None):
        owed.append((name, identity, facts, video_tools._pointed(ctx, attempt, model, "bill")))
        return real(root, name, identity, facts)

    monkeypatch.setattr(obligations, "add", add)
    priced = registry.execute_result("recover_video", {"request_id": attempt, "refresh_price": True})
    assert (_facts(priced)["actual_cost_usd"], _facts(priced)["cost_final"]) == (0.5, True), priced.text
    assert owed and set(map(str, owed)) == {str((VIDEO_PRICE_RECOVERY_SET, attempt, {"task_id": ctx.task_id}, None))}
    assert provider.requests.count(("POST", "/api/v1/videos")) == 1


def test_first_retail_bill_survives_a_later_byok_media_reply(world, monkeypatch):
    registry, ctx = world
    provider = _openrouter(monkeypatch,
                           _job(status="completed", usage={"cost": 0.3, "is_byok": False}),
                           _done(cost=None, usage={"cost": 0.05, "is_byok": True,
                                                  "cost_details": {"upstream_inference_cost": 0.45}}))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    settle, written = usage_accounting.settle_attempt, []

    def lose_first(*args, **kwargs):
        written.append(kwargs.get("cost_usd"))
        if len(written) == 1:
            raise OSError("fixture: first ledger write failed")
        return settle(*args, **kwargs)

    monkeypatch.setattr(usage_accounting, "settle_attempt", lose_first)
    recovered = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert recovered.code == "OK" and written == [0.3, 0.3], recovered.text
    assert (_facts(recovered)["actual_cost_usd"], _facts(recovered)["cost_final"]) == (0.3, True)
    assert video_tools._read(ctx, attempt, "terminal", _ARGS["model"])[0]["price"] == {"cost_usd": 0.3, "basis": ""}
    assert video_tools._pointed(ctx, attempt, _ARGS["model"], "bill") is None
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                                 ("GET", "/api/v1/videos/job_1"), ("GET", "/api/v1/videos/job_1/content?index=0")]


def test_unpriced_media_reply_can_be_retrieved_without_the_status_service(world, monkeypatch):
    registry, ctx = world
    status = ("GET", "/api/v1/videos/job_1")
    content = ("GET", "/api/v1/videos/job_1/content?index=0")
    provider = _openrouter(monkeypatch, _job(status="completed"), _done(cost=None), httpx.Response(503))

    def broken_download(request):
        raise httpx.ConnectError("fixture: content connection interrupted", request=request)

    provider.script[content] = [broken_download, MP4]
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    broken = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert broken.code == "VIDEO_DOWNLOAD_FAILED", broken.text
    assert video_tools._pointed(ctx, attempt, _ARGS["model"], "bill") is None
    assert video_tools._pointed(ctx, attempt, _ARGS["model"], "media")[0]["content_url"].endswith(content[1])
    recovered = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    facts = _facts(recovered)
    assert recovered.code == "OK" and (facts["actual_cost_usd"], facts["cost_final"]) == (None, False), recovered.text
    assert Path(facts["video"]["absolute_path"]).read_bytes() == MP4
    assert provider.requests == [("POST", "/api/v1/videos"), status, status, content, content]


@pytest.mark.parametrize("nested_byok", [False, True], ids=["nested-retail", "nested-byok-stays-with-job"])
def test_nested_billing_mode_of_a_failed_job_is_authoritative(world, monkeypatch, nested_byok):
    registry, ctx = world
    fee = {"cost": 0.05}
    provider = _openrouter(monkeypatch,
                           _job(status="failed", error={"usage": {**fee, "is_byok": nested_byok}}),
                           _job(status="failed", usage=fee),
                           _job(status="failed", usage={**fee, "cost_details": {"upstream_inference_cost": 0.4}}))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    recover = {"request_id": attempt, "refresh_price": True, "wait_sec": 0}
    observed = registry.execute_result("recover_video", recover)
    assert observed.code == "VIDEO_GENERATION_ENDED", observed.text
    if nested_byok:
        assert not _facts(observed)["cost_final"]
        monkeypatch.setattr(video_tools, "_HELD", type(video_tools._HELD)())
        assert not _facts(registry.execute_result("recover_video", recover))["cost_final"]
        observed = registry.execute_result("recover_video", recover)
    expected = 0.45 if nested_byok else 0.05
    assert _facts(observed)["actual_cost_usd"] == pytest.approx(expected) and _facts(observed)["cost_final"]
    recorded = _row(ctx.drive_root, attempt)
    basis = (recorded.get("provider_price_receipt") or {}).get("cost_basis") or recorded.get("cost_basis")
    assert basis == (BYOK_COST_BASIS if nested_byok else None)
    assert provider.requests == [("POST", "/api/v1/videos")] + [("GET", "/api/v1/videos/job_1")] * (3 if nested_byok else 1)
