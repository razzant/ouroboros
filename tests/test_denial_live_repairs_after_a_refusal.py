"""An ordinary settled refusal holds no immediate repair.

A typed Codex content-policy denial sends the walk to the next configured model, and that model refuses the request
for good (HTTP 400). The settled-refusal hold that keeps a binding from being dialed again automatically after a
wait  must not reach the repairs of the live attempt
itself: the same-round retry without the refused image, and the strict-shrink retry after a context overflow. Each
is a second physical send to the same route, in the same round, and it is answered.

The real loop over the scripted engine: the primary answers through the Claudexor gateway fixture (its typed
denial); the spare is a direct-API route whose every call is a real physical attempt (reservation, ledger, the
dispatch predicate), with only the provider's answer scripted. No product code is patched; only the harness's own
no-sleep stubs apply.
"""

from copy import deepcopy
import json
from types import SimpleNamespace

import httpx

from ouroboros import capability_evidence, context, loop_llm_call, loop_transport, usage_accounting as ua, vision_routing as vr
from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch
from tests._native_model_testing import live_wait as live_wait, main_call as main_call, setup as setup  # noqa: F401 - fixtures
from tests._native_model_testing import _DENIED, _run_sibling_loop, _sibling_main  # noqa: F401 -- the shared scripted engine and its fixtures

PRIMARY = "exact-model"  # the Claudexor route the gateway fixture serves (account-a)
SPARE = "openai::sibling-api"
IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
DIGEST, = vr._url_digest(IMAGE),
BODIES = 6  # earlier tool answers of the conversation: bodies the refusal passes reclaim before the repair
STATED = ("Requested token count exceeds the model's maximum context length of 20000 tokens. You requested a total "
          "of 20000 tokens: 19000 tokens from the input messages and 1000 tokens for the completion.")


def _refused(code, message):
    return httpx.HTTPStatusError(message, request=httpx.Request("POST", "https://fixture.invalid"),
                                 response=httpx.Response(400, json={"error": {"message": message, "code": code}}))


def _refuse(error):
    raise error


def _reply(number):
    return {"role": "assistant", "content": f"answered #{number}"}, {"prompt_tokens": 1, "completion_tokens": 1}


def _spare_round(main_call, monkeypatch, first_answer, *, with_image=False, bodies=0):
    """The real round loop: the primary declines on every ask; each call to the spare is a physical attempt. The
    spare's first call raises ``first_answer`` (a completed HTTP 400); every later call answers with its send's
    number. Returns what left the host and how the run ended."""
    ctx, gateway, owner, events, _decide, _observations = main_call
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", SPARE)
    monkeypatch.setattr(capability_evidence, "canonical_evidence_root", lambda: ctx.drive_root / "evidence")
    tools = _sibling_main(monkeypatch, ctx, owner, [SPARE], accounts=("account-b",))
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", SPARE)

    def route_evidence(task, **_kwargs):
        if task["model"] == SPARE:
            return ({"model": SPARE, "provider": "openai"}, SimpleNamespace(
                route_fp="api-route", status="confirmed", stale=False, window_tokens=300_000, source_id="",
                source="advertised", credential_profile_id="", account_fingerprint=""))
        return ({"model": task["model"], "provider": "claudexor"}, SimpleNamespace(
            route_fp="capacity-account-a", status="confirmed", stale=False, window_tokens=900_000, source_id="codex",
            source="advertised", credential_profile_id="account-a", account_fingerprint="fingerprint-a"))

    monkeypatch.setattr(context, "_context_fit_route", route_evidence)
    for index in range(bodies):  # earlier tool answers of this conversation: bodies a refusal pass may reclaim
        ctx.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"read-{index}", "type": "function", "function": {"name": "read", "arguments": "{}"}}]})
        ctx.messages.append({"role": "tool", "tool_call_id": f"read-{index}", "content": "line of a file\n" * 400})
    if with_image:
        ctx.messages.append({"role": "user", "content": [
            {"type": "text", "text": "What is on the picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}}]})
    sent, primary_sent, waits = [], [], []
    original_send = ctx.llm._chat_remote

    def send(target, messages, schemas, *args, **kwargs):
        if target["provider"] != "openai":
            return original_send(target, messages, schemas, *args, **kwargs)
        body = {"messages": deepcopy(messages), "tools": schemas or [], "model": "sibling-api", "max_tokens": 64_000}
        request = _attempt_request(target, body)
        number = len(sent)
        sent.append(SimpleNamespace(
            round=request.physical_context.round_id if request.physical_context else None,
            images=sorted(vr.candidate_images(request.candidate_raw_sha256) or ())))
        return ua.execute_physical_attempt(
            request, lambda: _refuse(first_answer) if number == 0 else _reply(number),
            before_dispatch=_candidate_before_dispatch(body, request),
            extractor=lambda _response: ({"prompt_tokens": 1, "completion_tokens": 1}, 0.0, True))

    monkeypatch.setattr(ctx.llm, "_chat_remote", send)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda seconds, _wake: waits.append(seconds) or False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_k: {"kind": "upstream_http", "status_code": 200})
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)  # the harness's no-sleep stub
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", lambda *_, **_kw: {})
    create, gateway.results, gateway.dispatch = gateway.create_model_operation, [], []

    def scripted(ref, *, idempotency_key, **options):  # the primary's one answer, whatever account asks
        if idempotency_key not in gateway.accepted_operations:
            value, state = deepcopy(_DENIED)  # the primary's settled refusal, as the harness's own steps are shaped
            gateway.results.append(value)
            gateway.dispatch.append(state)
            primary_sent.append(gateway.uploads[-1][0]["model"])
        return create(ref, idempotency_key=idempotency_key, **options)

    monkeypatch.setattr(gateway, "create_model_operation", scripted)
    text, usage, notes, trace = _run_sibling_loop(ctx, tools, events)
    return SimpleNamespace(
        text=text, usage=usage, notes=notes, sent=sent, primary=primary_sent, waits=waits,
        written=json.dumps(list(events.queue), default=str),  # every checkpoint and log row the round wrote
        source=(trace.get("forced_finalization") or {}).get("source"))


def _first_round_sends(run):
    """The spare's sends of its first round: the refused request and what followed it in that same round."""
    first = run.sent[0].round
    assert first, "each physical attempt carries its round id"
    return [send for send in run.sent if send.round == first]


def test_an_image_strip_retry_is_sent_after_another_model_declined(main_call, monkeypatch):
    """The primary declines under the Codex content policy; the spare refuses the request carrying an inline
    image with a 400. The spare is asked again at once, in the same round, without the image: a second physical send
    to the same route, and its answer ends the round."""
    run = _spare_round(main_call, monkeypatch, _refused("invalid_value", "Image input is not supported for this model."),
                       with_image=True)
    assert run.primary[:1] == [PRIMARY] and run.waits == []
    own = _first_round_sends(run)
    assert [send.images for send in own] == [[DIGEST], []]  # the refused request, then the retry without the image
    assert run.text == "answered #1"  # the retry's own answer, not a skip notice or a later send's
    routes = run.usage.get(vr.REFUSED_IMAGES_KEY) or {}
    assert any(DIGEST in refused for refused in routes.values())  # kept under the route that refused it
    assert "image_refusal_retry" in run.written  # the retry has its own record, apart from a fallback send
    assert not any(word in " ".join(run.notes) for word in ("was not sent", "refused this request for good"))


def test_a_strict_shrink_repair_is_sent_after_another_model_declined(main_call, monkeypatch):
    """The primary declines under the Codex content policy; the spare's 400 states its context limit. The
    refusal passes reclaim earlier bodies and the spare is asked again at once, in the same round, with a strictly
    smaller request: a second physical send to the same route, and its answer ends the round."""
    run = _spare_round(main_call, monkeypatch, _refused("context_length_exceeded", STATED), bodies=BODIES)
    assert run.primary[:1] == [PRIMARY] and run.waits == []
    own = _first_round_sends(run)
    assert len(own) == 2 and own[0].images == own[1].images == []  # the overflowed request, then its repair
    assert run.text == "answered #1"  # the repair's own answer, not a skip notice or a later send's
    assert "context_overflow_retry_skipped" not in run.written and run.source != "same_route_refusal_no_resend"
    assert not any(word in " ".join(run.notes) for word in ("was not sent", "refused this request for good"))
