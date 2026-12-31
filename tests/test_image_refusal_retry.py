"""A route that refuses a request carrying images gets one same-round retry without them.

A refusal is an observation about one request (an unsupported image, a size or
count limit, a content filter look the same), never a fact about the route. So a
completed 400/422 or 404/415 of a Main request that physically carried images, or
a 5xx once the ordinary same-request retries used their whole attempt budget,
earns ONE retry in the same round on the same model, route, account and output
reserve, with only the images that route has not answered with yet projected as text
(Auto: a caption from a route that did not refuse them, else a marker; Inline: a
marker). When it has answered with each, when a 404 speaks for the route or when their
number may be the reason, all of them go. Success keeps that memory for the rest of the
task, never on disk; failure keeps both errors and learns nothing. Auth, quota, rate
limits, policy, context overflow, deadlines and unknown outcomes never earn it.
An attached original an earlier answer read changes none of this, but what a refusal
beside it teaches holds only for requests that carry an original too.
A VLM or caption refusal is remembered the same way without a retry, and a route that
refused an image is not offered it again; the mind may still ask it about one image alone
when the refusal was not certainly that image's own.

Every provider call here is a real physical attempt of its own final candidate
(reservation, sealing, the dispatch predicate, the ledger): only the provider's
answer is scripted.
"""

from __future__ import annotations

import copy
import json
import socket
import sys
from dataclasses import replace

import httpx
import pytest

from ouroboros import capability_evidence, loop, loop_llm_call, usage_accounting as ua
from ouroboros import vision_routing as vr
from ouroboros.llm import LLMClient, ProviderPolicyRefusal
from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch
from ouroboros.loop_llm_call import RETRY_ATTEMPTS_SPENT_KEY, RETRY_WALL_EXHAUSTED_KEY
from ouroboros.tools.registry import ToolRegistry
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture

MAIN = "openai::acme-vision-1"
CAPTIONER = "openai::acme-captioner-1"
IMAGE_A = "data:image/png;base64,QUFBQQ=="
IMAGE_B = "data:image/png;base64,QkJCQg=="
IMAGE_C = "data:image/png;base64,Q0NDQw=="
DIGEST_A, DIGEST_B, DIGEST_C = vr._url_digest(IMAGE_A), vr._url_digest(IMAGE_B), vr._url_digest(IMAGE_C)
WORDS = "Image input is not supported for this model"


class _ProviderError(Exception):
    """A completed HTTP error answer, shaped like the SDK's status errors."""

    def __init__(self, status: int, message: str = WORDS, code: str = "image_not_supported"):
        super().__init__(f"Error code: {status} - {message}")
        self.status_code = status
        self.body = {"error": {"message": message, "code": code}}


def _died():
    error = RuntimeError("Connection error.")
    error.__cause__ = httpx.ReadError("socket died after dispatch")
    return error


class _Policy(ProviderPolicyRefusal):
    """Fixture refusal: the host policy permits no connection for this call."""


class _Provider:
    """``llm.chat`` whose every call is a real physical attempt of its own final candidate."""

    def __init__(self, root, answer):
        self.root, self.answer = root, answer
        self.sent, self.texts, self.captions = [], [], []

    def default_model(self):
        return MAIN

    def vision_query(self, _prompt, _images, **kwargs):
        self.captions.append(kwargs.get("model"))
        return "a red square", {"cost": 0.0}

    def chat(self, **kwargs):
        target = LLMClient()._resolve_remote_target(kwargs["model"])
        candidate = {"model": target["resolved_model"], "messages": copy.deepcopy(kwargs["messages"]),
                     "max_tokens": kwargs["max_tokens"]}
        request = replace(_attempt_request(target, candidate), drive_root=self.root, task_id="t-img",
                          root_task_id="t-img", reservation_usd=0.01)

        def send():
            self.sent.append(vr.candidate_images(request.candidate_raw_sha256))
            self.texts.append(json.dumps(candidate["messages"]))
            outcome = self.answer(len(self.sent), self.sent[-1])
            if isinstance(outcome, BaseException):
                raise outcome
            return {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}

        ua.execute_physical_attempt(request, send, before_dispatch=_candidate_before_dispatch(candidate, request),
                                    extractor=lambda _r: ({"prompt_tokens": 1, "completion_tokens": 1}, 0.0, True))
        return ({"role": "assistant", "content": "done"},
                {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0, "provider": "openai"})


def _refuse_images(error=lambda: _ProviderError(400), only=None):
    """Refuse every send that carries an image (or only ``only``); answer the rest."""
    return lambda _n, images: error() if images and (only is None or only in images) else "ok"


@pytest.fixture
def root(monkeypatch, tmp_path):
    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    (data / "logs").mkdir(parents=True)
    for key, value in {
        "OPENAI_API_KEY": "k", "OPENROUTER_API_KEY": "k", "OUROBOROS_DATA_DIR": str(data),
        "OUROBOROS_SETTINGS_PATH": str(data / "settings.json"), "TOTAL_BUDGET": "100",
        "OUROBOROS_IMAGE_INPUT_MODE": "auto", "OUROBOROS_MODEL": MAIN, "OUROBOROS_MODEL_LIGHT": "",
        "OUROBOROS_MODEL_VISION": "", "OUROBOROS_MODEL_FALLBACKS": "",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACK", raising=False)

    def no_network(*_args, **_kwargs):
        raise OSError("network disabled in the image refusal contract")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda _ctx: False)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    return data


def _messages(*urls):
    return [{"role": "system", "content": "SYS"},
            {"role": "user", "content": [{"type": "text", "text": "What is on the picture?"},
                                         *({"type": "image_url", "image_url": {"url": url}} for url in urls)]}]


READ_PDF = {"type": "file", "file": {"filename": "scan.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjc="}}


def _beside_a_read_pdf(*urls):
    """``_messages`` whose question also carries a PDF that is not new: nothing leaves it out of a retry."""
    system, user = _messages(*urls)
    return [system, {**user, "content": [*user["content"], READ_PDF]}]


def _round(root, provider, *, messages=None, usage=None, round_idx=1, progress=None, plan=None):
    tools = ToolRegistry(repo_dir=root.parent, drive_root=root)
    tools._ctx.task_id = "t-img"
    return loop._RoundModelCallContext(
        llm=provider, messages=_messages(IMAGE_A) if messages is None else messages,
        tools=tools, context_fit_plan=plan,
        active_model=MAIN, tool_schemas=[], active_effort="medium", max_retries=3,
        drive_logs=root / "logs", task_id="t-img", round_idx=round_idx, event_queue=None,
        accumulated_usage={} if usage is None else usage, task_type="task", active_use_local=False,
        active_context_mode="max", drive_root=root, model_role="main",
        emit_progress=progress.append if progress is not None else None)


def _events(root, kind):
    path = root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    return [row for row in rows if row.get("type") == kind or row.get("checkpoint_kind") == kind]


def _ledger(root):
    """Each attempt's current state, in write order (the usage store keeps one row per attempt)."""
    from tests._usage_store_testing import ledger_rows

    return {row["attempt_id"]: row["state"] for row in ledger_rows(root) if row.get("kind", "attempt") == "attempt"}


def _main_plan():
    from tests.test_context_fit_integration import _plan

    return replace(_plan(preferred="max"), model=MAIN, provider="openai")


# ---------------------------------------------------------------------------
# The physical fact: which images a final candidate carried
# ---------------------------------------------------------------------------

def test_a_final_candidate_records_the_images_it_carries_in_every_wire_shape(root):
    client = LLMClient()
    openai_target = client._resolve_remote_target(MAIN)
    with_image = {"model": "acme-vision-1", "messages": _messages(IMAGE_A, IMAGE_B), "max_tokens": 8}
    request = _attempt_request(openai_target, with_image)
    assert vr.candidate_images(request.candidate_raw_sha256) == {DIGEST_A, DIGEST_B}

    # Anthropic splits a data URL into media type and data: the same image, the same key.
    anthropic_target = client._resolve_remote_target("anthropic::acme-claude-1")
    native = client._build_remote_candidate(anthropic_target, _messages(IMAGE_A), "high", 128, "auto", None, None)
    assert json.dumps(native).count("QUFBQQ==") == 1 and IMAGE_A not in json.dumps(native)
    assert vr.candidate_images(_attempt_request(anthropic_target, native).candidate_raw_sha256) == {DIGEST_A}

    text_only = _attempt_request(openai_target, {"model": "acme-vision-1", "messages": _messages(), "max_tokens": 8})
    assert vr.candidate_images(text_only.candidate_raw_sha256) == frozenset()
    assert vr.candidate_images("never-recorded") is None


# ---------------------------------------------------------------------------
# The trigger: a completed structural refusal of a request that carried images
# ---------------------------------------------------------------------------

def _capture(status, *, images=True, state="unresolved", messages=_messages):
    payload = {"model": "m", "messages": messages(IMAGE_A) if images else messages(), "max_tokens": 8}
    request = _attempt_request(LLMClient()._resolve_remote_target(MAIN), payload)
    return ua.PhysicalAttemptCapture(
        attempt_id="refused", model=request.model, provider=request.provider, state=state,
        candidate_measurement_kind="canonical_json_v1", candidate_raw_sha256=request.candidate_raw_sha256,
        provider_status_code=status, provider_code="image_not_supported")


@pytest.mark.parametrize("kind,status,extra,earns", [
    ("bad_request", 400, {}, True),
    ("bad_request", 422, {}, True),
    ("provider_error", 404, {}, True),
    ("provider_policy_refusal", None, {}, False),
    ("deadline_exhausted", None, {}, False),
    ("provider_outcome_unknown", None, {}, False),
], ids=lambda value: str(value))
def test_only_a_completed_structural_refusal_earns_the_retry(root, kind, status, extra, earns):
    usage = {"_last_llm_error_kind": kind, "_last_llm_provider_message": WORDS, **extra}
    facts = vr.image_refusal(usage, _capture(status))
    assert (facts is not None) is earns
    if earns:
        assert facts["status"] == status and facts["message"] == WORDS and facts["digests"] == {DIGEST_A}


def test_the_trigger_needs_images_in_the_physical_candidate_not_the_money_state(root):
    usage = {"_last_llm_error_kind": "bad_request"}
    assert vr.image_refusal(usage, _capture(400, images=False)) is None
    # A completed 400 is "unresolved" in the ledger too; the money state says nothing about the outcome.
    assert vr.image_refusal(usage, _capture(400, state="unresolved")) is not None
    assert vr.image_refusal(usage, _capture(400, state="settled")) is not None


@pytest.mark.parametrize("kind,status", [
    ("bad_request", 400),
    ("bad_request", 422),
    ("provider_error", 404),
    ("provider_error", 415),
    ("provider_transient", 503),
])
def test_a_completed_refusal_beside_a_read_original_counts_and_is_marked_so(root, kind, status):
    """Each refusal that earns the retry for the image alone earns it beside a read original too."""
    usage = {"_last_llm_error_kind": kind, "_last_llm_provider_message": WORDS,
             RETRY_WALL_EXHAUSTED_KEY: True, RETRY_ATTEMPTS_SPENT_KEY: True}
    alone, refused = vr.image_refusal(usage, _capture(status)), _capture(status, messages=_beside_a_read_pdf)
    assert alone["digests"] == {DIGEST_A} and "beside_original" not in alone
    assert vr.image_refusal(usage, refused) == {**alone, "beside_original": True}
    assert vr.image_refusal({**usage, "_pending_transport_outcome": {"attempt_id": "refused"}}, refused) is None
    if kind == "provider_transient":  # a series that did not spend its attempts is no refusal beside it either
        assert vr.image_refusal({**usage, RETRY_ATTEMPTS_SPENT_KEY: False}, refused) is None


def test_the_retry_wall_tells_a_spent_attempt_budget_from_a_deadline_stop(root, tmp_path, monkeypatch):
    def failing(**_kwargs):
        raise _ProviderError(503, "upstream overloaded", "server_error")

    llm = type("LLM", (), {"chat": staticmethod(failing), "default_model": lambda self: MAIN})()
    spent: dict = {}
    loop_llm_call.call_llm_with_retry(llm, _messages(), MAIN, None, "low", 3, tmp_path, "t", 1, None, spent, "task")
    assert spent[RETRY_WALL_EXHAUSTED_KEY] is True and spent[RETRY_ATTEMPTS_SPENT_KEY] is True

    # One attempt is no series: a 5xx blip on a fallback-chain candidate (attempt_cap=1) keeps its pixels.
    single: dict = {}
    loop_llm_call.call_llm_with_retry(llm, _messages(), MAIN, None, "low", 3, tmp_path, "t", 1, None, single, "task",
                                      attempt_cap=1)
    assert single[RETRY_WALL_EXHAUSTED_KEY] is True and single[RETRY_ATTEMPTS_SPENT_KEY] is False
    assert vr.image_refusal({**single, "_last_llm_error_kind": "provider_transient"}, _capture(503)) is None

    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: False)
    stopped: dict = {}
    loop_llm_call.call_llm_with_retry(llm, _messages(), MAIN, None, "low", 3, tmp_path, "t", 1, None, stopped, "task")
    assert stopped[RETRY_WALL_EXHAUSTED_KEY] is True and stopped[RETRY_ATTEMPTS_SPENT_KEY] is False
    # The marker never outlives its invocation: a usable answer clears both twins.
    ok = {"_llm_retry_attempts_spent": True}
    llm_ok = type("LLM", (), {"chat": staticmethod(lambda **_kw: ({"role": "assistant", "content": "fine"}, {})),
                              "default_model": lambda self: MAIN})()
    loop_llm_call.call_llm_with_retry(llm_ok, _messages(), MAIN, None, "low", 3, tmp_path, "t", 1, None, ok, "task")
    assert RETRY_ATTEMPTS_SPENT_KEY not in ok and RETRY_WALL_EXHAUSTED_KEY not in ok


# ---------------------------------------------------------------------------
# The retry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("with_plan", [False, True], ids=["no-fit-plan", "fit-plan"])
def test_refusal_then_text_retry_answers_on_the_same_model_and_remembers_only_that_image(
        root, monkeypatch, with_plan):
    progress: list = []
    provider = _Provider(root, _refuse_images(only=DIGEST_A))
    ctx = _round(root, provider, progress=progress, plan=_main_plan() if with_plan else None)
    if with_plan:
        ctx.active_model = ctx.context_fit_plan.model
    chain = []
    monkeypatch.setattr(loop, "_run_cross_model_fallback_chain", lambda **kw: chain.append(kw) or (None,) * 5)
    keyed, route_key = [], vr.image_route_key

    def spy(model, role="vision", pin=None):
        keyed.append((sys._getframe(1).f_code.co_name, model, role, pin))
        return route_key(model, role, pin)

    monkeypatch.setattr(vr, "image_route_key", spy)
    msg, _cost, _mode = loop._call_round_model(ctx)

    assert msg == {"role": "assistant", "content": "done"}
    assert provider.sent == [{DIGEST_A}, frozenset()]
    assert provider.captions == []  # every automatic caption candidate is the refusing route
    assert 'HTTP 400, code image_not_supported: \\"Image input is not supported for this model\\"' in provider.texts[1]
    assert sorted(_ledger(root).values()) == ["settled", "unresolved"]
    usage = ctx.accumulated_usage
    assert list(usage[vr.REFUSED_IMAGES_KEY][vr.image_route_key(MAIN)]) == [DIGEST_A]
    # The retry records under the round's own role and account binding (``task_model_binding``), as it sent.
    assert ("retry_refused_image_round", MAIN, "main", None) in keyed
    assert vr._PENDING_REFUSALS_KEY not in usage and "_last_llm_error_kind" not in usage
    [event] = _events(root, "image_refusal_retry")
    assert (event["outcome"], event["status_code"], event["replaced_by"]) == ("answered", 400, ["marker"])
    assert WORDS in progress[0] and "retried with a note" in progress[0]
    # The round answered: no fallback route, no cooldown, and no capability fact on disk.
    loop._recover_failed_round(
        ctx, ctx.tools, msg, None, context_fit_plan=ctx.context_fit_plan, active_context_mode="max",
        emit_progress=progress.append)
    assert chain == []
    store = root / "state" / "capability_evidence.json"
    assert not store.exists() or not capability_evidence._load(root).get(vr.EVIDENCE_NAMESPACE)

    # The next round does not ask the route for that image again; a new image goes as pixels.
    ctx.messages += [msg, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE_B}}]}]
    ctx.round_idx = 2
    msg2, _cost, _mode = loop._call_round_model(ctx)
    assert msg2 is not None and provider.sent[2:] == [{DIGEST_B}]
    assert WORDS in provider.texts[2]


def test_auto_captions_a_refused_image_with_a_route_that_did_not_refuse_it(root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MAIN)  # the explicit slot is the refusing route
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", CAPTIONER)
    provider = _Provider(root, _refuse_images())
    msg, _cost, _mode = loop._call_round_model(_round(root, provider))
    assert msg is not None and provider.sent == [{DIGEST_A}, frozenset()]
    assert provider.captions == [CAPTIONER]
    assert "a caption replaces it] [image caption: a red square]" in provider.texts[1]
    assert _events(root, "image_refusal_retry")[0]["replaced_by"] == ["caption"]


def test_inline_retries_with_a_marker_and_starts_no_caption_call(root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", CAPTIONER)
    progress: list = []
    provider = _Provider(root, _refuse_images(lambda: _ProviderError(404, "No endpoints found that support image input", "404")))
    msg, _cost, _mode = loop._call_round_model(_round(root, provider, progress=progress))
    assert msg is not None and provider.sent == [{DIGEST_A}, frozenset()] and provider.captions == []
    assert "Inline mode keeps this image out of this route" in provider.texts[1]
    assert 'HTTP 404: \\"No endpoints found that support image input\\"' in provider.texts[1]
    assert "No endpoints found that support image input" in progress[0]


@pytest.mark.parametrize("error,retried", [
    (lambda: _ProviderError(400), True),
    (lambda: _ProviderError(422), True),
    (lambda: _ProviderError(404, "No endpoints found that support image input", "404"), True),
    (lambda: _ProviderError(415, "This media type is not accepted here", "media_type"), True),
    (lambda: _ProviderError(500, "image input is not supported", "server_error"), True),
    (_died, False),
], ids=["400", "422", "404", "415", "spent-5xx", "unknown-outcome"])
def test_a_completed_refusal_beside_a_read_original_retries_with_it_and_holds_only_beside_one(
        root, monkeypatch, error, retried):
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    provider = _Provider(root, _refuse_images(error))
    ctx = _round(root, provider, messages=_beside_a_read_pdf(IMAGE_A))
    msg, _cost, _mode = loop._call_round_model(ctx)
    assert provider.texts and all("JVBERi0xLjc=" in text for text in provider.texts)
    if not retried:
        assert msg is None and all(images == {DIGEST_A} for images in provider.sent)
        assert _events(root, "image_refusal_retry") == [] and vr.REFUSED_IMAGES_KEY not in ctx.accumulated_usage
        return
    *series, last = provider.sent  # the refused attempt (for a 5xx, its spent series), then the retry
    assert msg is not None and series and all(images == {DIGEST_A} for images in series) and last == frozenset()
    assert (len(series) > 1) is (error().status_code == 500)
    assert [row["outcome"] for row in _events(root, "image_refusal_retry")] == ["answered"]
    provider.answer = lambda _n, _images: "ok"
    del provider.sent[:]
    ctx.messages += [msg, {"role": "user", "content": "And now?"}]
    ctx.round_idx = 2
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [frozenset()]
    ctx.messages, ctx.round_idx = _messages(IMAGE_A), 3  # the same image, no original beside it
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [frozenset(), {DIGEST_A}]


def test_auto_may_caption_on_the_same_route_an_image_it_refused_only_beside_an_original(root):
    provider = _Provider(root, _refuse_images())
    msg, _cost, _mode = loop._call_round_model(_round(root, provider, messages=_beside_a_read_pdf(IMAGE_A)))
    assert msg is not None and provider.sent == [{DIGEST_A}, frozenset()]
    assert provider.captions == [MAIN]  # the pair was refused there, not the picture
    assert "beside an attached file earlier in the task" in provider.texts[1] and "JVBERi0xLjc=" in provider.texts[1]
    assert "a caption replaces it] [image caption: a red square]" in provider.texts[1]


def test_a_retry_refused_too_keeps_both_errors_and_learns_nothing(root):
    progress: list = []
    provider = _Provider(root, lambda _n, images: _ProviderError(400) if images
                         else _ProviderError(400, "Unsupported value: temperature", "unsupported_value"))
    ctx = _round(root, provider, progress=progress)
    msg, _cost, _mode = loop._call_round_model(ctx)
    assert msg is None and provider.sent == [{DIGEST_A}, frozenset()]
    assert vr.REFUSED_IMAGES_KEY not in ctx.accumulated_usage
    [event] = _events(root, "image_refusal_retry")
    assert event["outcome"] == "failed" and event["provider_message"] == WORDS
    assert event["retry_error"]["provider_message"] == "Unsupported value: temperature"
    assert event["retry_error"]["status_code"] == 400
    assert [row["provider_message"] for row in _events(root, "llm_api_error")] == [
        WORDS, "Unsupported value: temperature"]
    assert WORDS in progress[0] and "failed too" in progress[0]
    # Nothing was learned: the next round sends the image as pixels again.
    provider.answer = lambda _n, _images: "ok"
    ctx.round_idx = 2
    assert loop._call_round_model(ctx)[0] is not None and provider.sent[2:] == [{DIGEST_A}]


@pytest.mark.parametrize("error", [
    lambda: _ProviderError(401, "invalid api key", "invalid_api_key"),
    lambda: _Policy("connection is not permitted"),
    _died,
], ids=["401", "policy", "unknown-outcome"])
def test_no_retry_for_auth_quota_rate_policy_overflow_or_unknown_outcome(root, monkeypatch, error):
    provider = _Provider(root, _refuse_images(error))
    ctx = _round(root, provider)
    chain = []
    monkeypatch.setattr(loop, "_run_cross_model_fallback_chain", lambda **kw: chain.append(kw) or (None, MAIN, False, None, "max"))
    msg, _cost, _mode = loop._call_round_model(ctx)
    assert msg is None and provider.sent and all(images == {DIGEST_A} for images in provider.sent)
    assert _events(root, "image_refusal_retry") == [] and vr.REFUSED_IMAGES_KEY not in ctx.accumulated_usage
    if provider.sent and isinstance(error(), _ProviderError) and error().status_code == 401:
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", CAPTIONER)
        loop._recover_failed_round(ctx, ctx.tools, None, None, context_fit_plan=None, active_context_mode="max",
                                   emit_progress=lambda *_a, **_k: None)
        assert chain, "without the retry the round recovers through the configured routes as before"


def test_a_single_server_error_then_ordinary_retry_keeps_the_pixels(root):
    provider = _Provider(root, lambda n, _images: _ProviderError(500, "temporary", "server_error") if n == 1 else "ok")
    ctx = _round(root, provider)
    assert loop._call_round_model(ctx)[0] is not None
    assert provider.sent == [{DIGEST_A}, {DIGEST_A}]
    assert vr.REFUSED_IMAGES_KEY not in ctx.accumulated_usage and _events(root, "image_refusal_retry") == []


def test_an_exhausted_server_error_series_retries_once_without_that_image(root):
    provider = _Provider(root, _refuse_images(lambda: _ProviderError(500, "image input is not supported", "server_error")))
    ctx = _round(root, provider)
    msg, _cost, _mode = loop._call_round_model(ctx)
    assert msg is not None and len(provider.sent) > 2
    assert provider.sent[:-1] == [{DIGEST_A}] * (len(provider.sent) - 1) and provider.sent[-1] == frozenset()
    assert list(ctx.accumulated_usage[vr.REFUSED_IMAGES_KEY][vr.image_route_key(MAIN)]) == [DIGEST_A]


def test_a_server_error_series_the_deadline_cut_short_earns_no_retry(root, monkeypatch):
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: False)
    provider = _Provider(root, _refuse_images(lambda: _ProviderError(500, "image input is not supported", "server_error")))
    ctx = _round(root, provider)
    assert loop._call_round_model(ctx)[0] is None
    assert provider.sent == [{DIGEST_A}] and _events(root, "image_refusal_retry") == []


def test_a_retry_whose_candidate_still_carries_the_image_never_leaves_the_host(root, monkeypatch):
    """The predicate is the authority: a candidate with a refused image is not sent."""
    monkeypatch.setattr(vr, "refused_images", lambda _routing: {})
    provider = _Provider(root, _refuse_images())
    ctx = _round(root, provider)
    msg, _cost, _mode = loop._call_round_model(ctx)
    assert msg is None and provider.sent == [{DIGEST_A}]  # the second candidate was refused before dispatch
    usage = ctx.accumulated_usage
    assert usage["_last_llm_error_kind"] == "bad_request" and usage["_last_llm_status_code"] == 400
    assert sorted(_ledger(root).values()) == ["released", "unresolved"]  # the retry was released, never dispatched
    assert _events(root, "image_refusal_retry")[0]["outcome"] == "not_sent"


@pytest.mark.parametrize("retry_kind", ["fit", "presend_size", "unknown"])
def test_image_retry_size_failure_reaches_recovery_but_unknown_never_repeats(root, monkeypatch, retry_kind):
    from ouroboros import loop_model_call

    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", CAPTIONER)

    def answer(_n, images):
        if images:
            return _ProviderError(400)
        if retry_kind == "provider_size":
            return _ProviderError(400, "maximum context length exceeded", "context_length_exceeded")
        return _died() if retry_kind == "unknown" else "ok"

    provider = _Provider(root, answer)
    caption = "caption " * (60_000 if retry_kind == "presend_size" else 2)
    monkeypatch.setattr(provider, "vision_query", lambda *a, **kw: (caption, {"cost": 0.0}))
    ctx = _round(root, provider, plan=replace(_main_plan(), window_tokens=100_000))
    passes = []
    # Hold the view fixed: the real recovery still consumes each pass once,
    # but an unchanged candidate must earn no physical retry.
    monkeypatch.setattr(loop_model_call, "_apply_refusal_pass",
                        lambda ctx, steps, *args, **_kw: passes.append(steps) or False)
    msg, _cost, _mode = loop._call_round_model(ctx)
    [event] = _events(root, "image_refusal_retry")
    if retry_kind in {"presend_size", "provider_size"}:
        assert msg is None
        assert ctx.accumulated_usage[loop_model_call.CONTEXT_REFUSAL_ROUND_KEY] == ctx.round_idx
        assert passes == list(loop_model_call.REFUSAL_PASSES)
        assert len(loop._context_overflow_retries(ctx.tools._ctx)) == 2
        assert loop_model_call.REFUSED_CANDIDATE_KEY not in ctx.accumulated_usage
        assert vr.REFUSED_IMAGES_KEY not in ctx.accumulated_usage
    else:
        assert not passes and loop_model_call.CONTEXT_REFUSAL_ROUND_KEY not in ctx.accumulated_usage
    if retry_kind == "presend_size":
        assert provider.sent == [{DIGEST_A}] and event["outcome"] == "not_sent"
        assert event["retry_error"]["error_kind"] == "context_overflow"
        [prediction] = _events(root, "context_fit_refused")
        assert prediction["cause"] == "known_window_prediction" and prediction["predicted_free_tokens"] < 0
        assert len(_events(root, "llm_api_error")) == 1  # only the original image refusal
    else:
        assert provider.sent == [{DIGEST_A}, frozenset()]
        assert event["outcome"] == ("answered" if retry_kind == "fit" else "failed")
        if retry_kind == "unknown":
            capture = loop.last_physical_attempt_capture()
            assert capture.state == "unresolved" and capture.provider_status_code is None
            assert vr.REFUSED_IMAGES_KEY not in ctx.accumulated_usage
        elif retry_kind == "fit":
            assert msg is not None and vr.REFUSED_IMAGES_KEY in ctx.accumulated_usage


# ---------------------------------------------------------------------------
# Several images: the route's own answers tell which of them pass
# ---------------------------------------------------------------------------

def _answered_with(root, *urls, progress=None, messages=_messages):
    """A task whose first round this route answered with ``urls``; its second round is next."""
    provider = _Provider(root, lambda _n, _images: "ok")
    ctx = _round(root, provider, messages=messages(*urls), progress=progress)
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [frozenset(map(vr._url_digest, urls))]
    provider.sent.clear()
    ctx.round_idx = 2
    return provider, ctx


def _left_out(ctx, model=MAIN, beside=False):
    route = vr.image_route_key(model) + (vr._BESIDE_ORIGINAL if beside else "")
    return set((ctx.accumulated_usage.get(vr.REFUSED_IMAGES_KEY) or {}).get(route) or {})


@pytest.mark.parametrize("mode", ["auto", "inline"])
def test_an_image_the_route_answered_with_stays_when_a_new_one_is_refused(root, monkeypatch, mode):
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", mode)
    progress: list = []
    provider, ctx = _answered_with(root, IMAGE_A, progress=progress)
    provider.answer = _refuse_images(only=DIGEST_C)
    ctx.messages = _messages(IMAGE_A, IMAGE_C)
    assert loop._call_round_model(ctx)[0] is not None
    assert provider.sent == [{DIGEST_A, DIGEST_C}, {DIGEST_A}]  # one repeat, and A is still seen
    assert _left_out(ctx) == {DIGEST_C}
    assert "with 2 images; this one was new since its last answer (HTTP 400" in provider.texts[-1]
    [event] = _events(root, "image_refusal_retry")
    assert (event["request_images"], event["left_out_images"], event["new_since_last_answer"]) == (2, 1, True)
    assert "with 2 images" in progress[0] and "1 of them (new since its last answer)" in progress[0]
    # What the route answered with is plain data: a paused task takes it into its next process.
    known = ctx.accumulated_usage[vr.ANSWERED_IMAGES_KEY]
    assert json.loads(json.dumps(known)) == known == {vr.image_route_key(MAIN): [DIGEST_A]}
    ctx.round_idx = 3
    assert loop._call_round_model(ctx)[0] is not None and provider.sent[2:] == [{DIGEST_A}]


def test_a_refusal_over_images_that_all_passed_before_leaves_out_all_of_them(root):
    provider, ctx = _answered_with(root, IMAGE_A, IMAGE_B)
    provider.answer = _refuse_images()
    assert loop._call_round_model(ctx)[0] is not None
    assert provider.sent == [{DIGEST_A, DIGEST_B}, frozenset()] and _left_out(ctx) == {DIGEST_A, DIGEST_B}
    assert provider.texts[-1].count("with 2 images; none of them was new since its last answer") == 2


def test_a_limit_on_the_number_of_images_does_not_hide_each_newest_one(root):
    """A route that takes two at most refuses the third whatever it shows. The first time the new image is left out;
    the second time their number may be the reason, so all go and the page opened next is seen."""
    third, fourth = "data:image/png;base64,RERERA==", "data:image/png;base64,RUVFRQ=="
    provider, ctx = _answered_with(root, IMAGE_A, IMAGE_B)
    provider.answer = lambda _n, images: _ProviderError(400, "At most 2 images") if len(images) > 2 else "ok"
    shown = [IMAGE_A, IMAGE_B]
    for ctx.round_idx, (url, seen) in enumerate([
            (IMAGE_C, {DIGEST_A, DIGEST_B}), (third, set()), (fourth, {vr._url_digest(fourth)})], 2):
        shown.append(url)
        ctx.messages = _messages(*shown)
        assert loop._call_round_model(ctx)[0] is not None and provider.sent[-1] == seen
    assert _left_out(ctx) == {DIGEST_A, DIGEST_B, DIGEST_C, vr._url_digest(third)}


def test_a_route_that_takes_no_images_any_more_is_answered_without_each_of_them(root):
    """A router's endpoints change in mid-task: its 404 is about the route, not about the image that came last."""
    progress: list = []
    provider, ctx = _answered_with(root, IMAGE_A, progress=progress)
    provider.answer = _refuse_images(lambda: _ProviderError(404, "No endpoints found that support image input", "404"))
    ctx.messages = _messages(IMAGE_A, IMAGE_C)
    assert loop._call_round_model(ctx)[0] is not None
    assert provider.sent == [{DIGEST_A, DIGEST_C}, frozenset()] and _left_out(ctx) == {DIGEST_A, DIGEST_C}
    assert "refused a request with 2 images (HTTP 404" in progress[0]
    # The route answered for each of them, so one alone is not asked there either.
    assert provider.texts[-1].count("this route refused this image earlier in the task (HTTP 404") == 2
    assert vr.refusal_check(ctx.accumulated_usage, [DIGEST_A], alone=True)(MAIN)


@pytest.mark.parametrize("known", [(IMAGE_A, IMAGE_C), (IMAGE_A,)], ids=["all-known", "one-new"])
def test_a_spent_server_failure_is_answered_without_any_image_and_blames_none(root, monkeypatch, known):
    """A server whose image part broke while its text part lives (a local one started again without its projector)
    still answers this very round. Which image it was, or whether any, nobody knows, and the words say so."""
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", CAPTIONER)
    progress: list = []
    provider, ctx = _answered_with(root, *known, progress=progress)
    provider.answer = _refuse_images(lambda: _ProviderError(503, "upstream overloaded", "server_error"))
    ctx.messages = _messages(IMAGE_A, IMAGE_C)
    both = {DIGEST_A, DIGEST_C}
    assert loop._call_round_model(ctx)[0] is not None and _left_out(ctx) == both
    assert provider.sent == [both] * (len(provider.sent) - 1) + [frozenset()]
    assert provider.texts[-1].count("not known to be the cause (HTTP 503") == 2
    assert "not known to be the cause (HTTP 503" in progress[0]


def test_the_mind_may_ask_about_one_image_of_a_refused_group_alone(root, monkeypatch):
    from ouroboros.tools import vision
    from tests.test_image_capability_contract import _child_image_refusal, _record_vlm_calls, _vlm_ctx

    provider = _Provider(root, _refuse_images())
    ctx = _round(root, provider, messages=_messages(IMAGE_A, IMAGE_B))
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [{DIGEST_A, DIGEST_B}, frozenset()]
    assert _left_out(ctx) == {DIGEST_A, DIGEST_B}
    usage = ctx.accumulated_usage
    assert provider.texts[-1].count("refused a request with 2 images (HTTP 400") == 2

    def ask(url, model=MAIN, **answer):
        calls = _record_vlm_calls(monkeypatch, **answer)
        return calls, vision._vlm_query(_vlm_ctx(_accumulated_usage=usage), "Describe.", image_url=url, model=model)

    assert ask(IMAGE_A) == ([MAIN], "the picture shows a cat")
    assert ask(IMAGE_A, model="")[0] == [MAIN]  # no route named and no other left
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", CAPTIONER)
    assert ask(IMAGE_A, model="")[0] == [CAPTIONER]  # a route that has refused nothing goes first
    # A caption is Main's own choice of a route: it never sends the image back to the one that refused the group.
    assert vr.refusal_check(usage, [DIGEST_A])(MAIN) and not vr.refusal_check(usage, [DIGEST_A], alone=True)(MAIN)
    # A picture cut from the owner's file has one recipient: that route is asked about it under the same rule.
    assert vision._route_refused(_vlm_ctx(_accumulated_usage=usage), MAIN, [{"url": IMAGE_A}]) == ""
    # Asked alone and refused: now it is this image's own refusal, and only this image's.
    assert ask(IMAGE_A, error=_child_image_refusal(MAIN))[0] == [MAIN]
    calls, said = ask(IMAGE_A)
    assert calls == [] and "this route refused this image earlier in the task (HTTP 404" in said
    assert "this route refused this image" in vision._route_refused(
        _vlm_ctx(_accumulated_usage=usage), MAIN, [{"url": IMAGE_A}])
    assert ask(IMAGE_B)[0] == [MAIN]


def test_a_refused_query_blames_an_image_only_when_it_carried_no_other(root):
    from ouroboros.tools import vision
    from tests.test_image_capability_contract import _child_image_refusal, _vlm_ctx

    usage: dict = {}
    vr.record_image_refusal(usage, MAIN, [DIGEST_A, DIGEST_B], {"status": 400})
    assert vr.refusal_check(usage, [DIGEST_A], alone=True)(MAIN) == ""
    assert "refused a request with 2 images (" in vr.refusal_check(usage, [DIGEST_A, DIGEST_B])(MAIN)
    # One screenshot named in two forms, the transcript's and the prepared one, is still the only image of its call.
    vision._vlm_failure(_vlm_ctx(_accumulated_usage=usage), "VLM_ANALYSIS_FAILED", _child_image_refusal(MAIN), MAIN,
                        [{"url": IMAGE_C}, {"url": URL}])
    for digest in (DIGEST_C, vr._url_digest(URL)):
        assert "this route refused this image" in vr.refusal_check(usage, [digest], alone=True)(MAIN)


def test_what_one_route_answered_with_is_known_of_no_other_model_or_account(root, monkeypatch):
    from types import SimpleNamespace

    from tests.test_llm_claudexor import MODEL as SUBSCRIPTION

    provider, ctx = _answered_with(root, IMAGE_A)
    provider.answer = _refuse_images(only=DIGEST_C)
    ctx.messages = _messages(IMAGE_A, IMAGE_C)
    for ctx.round_idx, (ctx.active_model, out) in enumerate([(CAPTIONER, {DIGEST_A, DIGEST_C}), (MAIN, {DIGEST_C})], 2):
        assert loop._call_round_model(ctx)[0] is not None and _left_out(ctx, ctx.active_model) == out
    # Equal model strings with different accounts are different routes here too.
    ctx.active_model = SUBSCRIPTION
    monkeypatch.setenv("OUROBOROS_MODEL", SUBSCRIPTION)
    answered = SimpleNamespace(candidate_image_digests=(DIGEST_A,), model=SUBSCRIPTION)
    monkeypatch.setenv("OUROBOROS_MODEL_ACCOUNTS", json.dumps({"main": "main-a"}))
    assert vr.settle_round_images(ctx, {"role": "assistant"}, answered) is None
    known = ctx.accumulated_usage[vr.ANSWERED_IMAGES_KEY]
    assert known[vr.image_route_key(SUBSCRIPTION, "main")] == [DIGEST_A]
    monkeypatch.setenv("OUROBOROS_MODEL_ACCOUNTS", json.dumps({"main": "main-b"}))
    assert vr.image_route_key(SUBSCRIPTION, "main") not in known


@pytest.mark.parametrize("retry_error,then_left_out", [
    (lambda: _ProviderError(400), {DIGEST_A, DIGEST_C}),
    (lambda: _ProviderError(503, "upstream overloaded", "server_error"), {DIGEST_C}),
], ids=["refused", "server-failure"])
def test_an_image_refused_again_in_the_retry_is_no_longer_known_to_pass(root, retry_error, then_left_out):
    """A route that stopped taking images it once answered with must not cost every later round two refusals."""
    provider, ctx = _answered_with(root, IMAGE_A)
    provider.answer = lambda _n, images: _ProviderError(400) if DIGEST_C in images else retry_error()
    ctx.messages = _messages(IMAGE_A, IMAGE_C)
    assert loop._call_round_model(ctx)[0] is None and provider.sent == [{DIGEST_A, DIGEST_C}, {DIGEST_A}]
    assert _left_out(ctx) == set()
    provider.answer, ctx.round_idx = _refuse_images(only=DIGEST_C), 3
    assert loop._call_round_model(ctx)[0] is not None and _left_out(ctx) == then_left_out


@pytest.mark.parametrize("mode", ["auto", "inline"])
def test_beside_a_read_original_only_the_new_image_goes_and_the_file_stays(root, monkeypatch, mode):
    """What the route answered with beside a file names the image that passes there. The refusal of a new one beside it
    holds for requests that carry a file: without one the same image goes to that route again."""
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", mode)
    progress: list = []
    provider, ctx = _answered_with(root, IMAGE_A, progress=progress, messages=_beside_a_read_pdf)
    provider.answer, ctx.messages = _refuse_images(only=DIGEST_C), _beside_a_read_pdf(IMAGE_A, IMAGE_C)
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [{DIGEST_A, DIGEST_C}, {DIGEST_A}]
    assert all("JVBERi0xLjc=" in text for text in provider.texts)
    assert _left_out(ctx) == set() and _left_out(ctx, beside=True) == {DIGEST_C}
    assert ("refused a request with 2 images beside an attached file; this one was new since its last answer (HTTP 400"
            in provider.texts[-1])
    [event] = _events(root, "image_refusal_retry")
    assert (event["request_images"], event["left_out_images"], event["new_since_last_answer"]) == (2, 1, True)
    assert "requests that carry an attached file for the rest of the task" in progress[0]
    ctx.messages, ctx.round_idx = _messages(IMAGE_A, IMAGE_C), 3
    assert loop._call_round_model(ctx)[0] is not None and provider.sent[2:] == [{DIGEST_A, DIGEST_C}, {DIGEST_A}]
    assert _left_out(ctx) == {DIGEST_C}


def test_a_refusal_beside_an_original_hides_no_image_from_the_retry_of_a_request_without_one(root, monkeypatch):
    """What passed alone stays known: the pair refused later says nothing of the image by itself."""
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    provider, ctx = _answered_with(root, IMAGE_A)
    provider.answer = lambda _n, images: _ProviderError(400) if images and (
        DIGEST_C in images or "JVBERi0xLjc=" in provider.texts[-1]) else "ok"
    ctx.messages = _beside_a_read_pdf(IMAGE_A)
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [{DIGEST_A}, frozenset()]
    assert _left_out(ctx) == set() and _left_out(ctx, beside=True) == {DIGEST_A}
    ctx.messages, ctx.round_idx = _messages(IMAGE_A, IMAGE_C), 3
    assert loop._call_round_model(ctx)[0] is not None and provider.sent[2:] == [{DIGEST_A, DIGEST_C}, {DIGEST_A}]
    assert _left_out(ctx) == {DIGEST_C}


@pytest.mark.parametrize("retry_error,still_known", [(lambda: _ProviderError(400), False), (_died, True)],
                         ids=["refused", "unknown-outcome"])
def test_a_second_refusal_beside_an_original_unlearns_only_what_passed_beside_one(root, retry_error, still_known):
    """Two refusals beside a file say nothing of the image alone; an unknown outcome teaches nothing, nor is it repeated."""
    provider, ctx = _answered_with(root, IMAGE_A, messages=_beside_a_read_pdf)
    alone, beside = vr.image_route_key(MAIN), vr.image_route_key(MAIN) + vr._BESIDE_ORIGINAL
    assert ctx.accumulated_usage[vr.ANSWERED_IMAGES_KEY] == {alone: [DIGEST_A], beside: [DIGEST_A]}
    provider.answer = lambda _n, images: _ProviderError(400) if DIGEST_C in images else retry_error() if images else "ok"
    ctx.messages = _beside_a_read_pdf(IMAGE_A, IMAGE_C)
    assert loop._call_round_model(ctx)[0] is None and provider.sent == [{DIGEST_A, DIGEST_C}, {DIGEST_A}]
    assert vr.REFUSED_IMAGES_KEY not in ctx.accumulated_usage
    assert ctx.accumulated_usage[vr.ANSWERED_IMAGES_KEY] == {
        alone: [DIGEST_A], **({beside: [DIGEST_A]} if still_known else {})}
    if not still_known:  # the next round leaves out both at once instead of buying a second refusal again
        ctx.round_idx = 3
        assert loop._call_round_model(ctx)[0] is not None and provider.sent[2:] == [{DIGEST_A, DIGEST_C}, frozenset()]
        assert _left_out(ctx) == set() and _left_out(ctx, beside=True) == {DIGEST_A, DIGEST_C}


def test_a_cut_frame_an_answer_read_stays_when_a_new_picture_beside_a_new_file_is_refused(chat, tmp_path, monkeypatch):
    """Over the real Chat wire: first the unread PDF goes, then only the picture no answer saw. The frame cut from the
    owner's clip is in every request, and the PDF is back in the last one."""
    from ouroboros.tools.vision_media import settle_media_seen
    from tests._openai_sse import streamed_reply
    from tests._vision_media_fixtures import GEMINI, PDF, PNG, _carried, _media_parts, originals, viewed
    from tests.test_vision_media_fit import _checkpoints, _main_round

    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    [frame], view = viewed(tmp_path, GEMINI, {"owner": True})

    def carried(request):
        body = json.loads(request.content)
        return originals(body), {_carried(part) for part in _media_parts(body) if part["type"] == "image_url"}

    def answer(request):
        if PNG in carried(request)[1]:
            return httpx.Response(400, json={"error": {"message": "Cannot read this picture", "code": "bad_part"}})
        return streamed_reply()

    ctx = _main_round(chat, monkeypatch, [{"role": "user", "content": "Look at the clip."}, *view], answer)
    assert loop._call_round_model(ctx)[0] is not None
    settle_media_seen(ctx.accumulated_usage, None, ctx.messages)  # as the loop does at an answer
    ctx.messages += [{"role": "assistant", "content": "A turquoise frame."},
                     {"role": "user", "content": chat.message(("dot.png", PNG), ("scan.pdf", PDF))}]
    ctx.round_idx = 2
    assert loop._call_round_model(ctx)[0] is not None
    assert list(map(carried, chat.sent)) == [
        ([], {frame}), ([PDF], {frame, PNG}), ([], {frame, PNG}), ([PDF], {frame})]
    files, images = _checkpoints(chat, "media_refusal_retry", "image_refusal_retry")
    assert (files["checkpoint_kind"], files["outcome"]) == ("media_refusal_retry", "failed")
    assert (images["checkpoint_kind"], images["outcome"]) == ("image_refusal_retry", "answered")
    assert (images["request_images"], images["left_out_images"], images["new_since_last_answer"]) == (2, 1, True)
    assert len(_left_out(ctx, GEMINI)) == 1 and not _left_out(ctx, GEMINI, beside=True)


# What the version before this memory left in a task after one request with IMAGE_A and IMAGE_B, as that version itself
# wrote it: a record per image, alike, with no word on how many images the request carried.
_REFUSED_BEFORE = {"code": "image_not_supported", "kind": "bad_request", "message": WORDS, "model": MAIN,
                   "projected": "marker", "status": 400, "via": "main"}
_FAILED_BEFORE = {"code": "server_error", "kind": "provider_transient", "message": "upstream overloaded", "model": MAIN,
                  "projected": "marker", "status": 503, "via": "main"}


@pytest.mark.parametrize("facts,words,may_ask", [
    (_REFUSED_BEFORE, "this route refused this image earlier in the task (HTTP 400", False),
    (_FAILED_BEFORE, "hit a server error on a request with an image, not known to be the cause (HTTP 503", True),
], ids=["refusal", "server-failure"])
def test_a_task_from_the_version_before_keeps_those_images_out_until_it_ends(root, monkeypatch, facts, words, may_ask):
    from ouroboros.tools import vision
    from tests.test_image_capability_contract import _record_vlm_calls, _vlm_ctx

    usage = {"_vision_refused_images": {"3b215bdc81f522b34f1eb4d9||acme-vision-1|": {
        "6afaedefcf341ac540ce3ffdd2f8a22894eadb81738b798d4d9fea36544c05a1": dict(facts),
        "e2fe610e79d8e04b8c46e98522a4b343298323b45416707d16688b51f611f8d2": dict(facts)}}}
    provider = _Provider(root, _refuse_images(only=DIGEST_C))
    ctx = _round(root, provider, messages=_messages(IMAGE_A, IMAGE_B), usage=usage)
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [frozenset()]
    assert provider.texts[0].count(words) == 2
    calls = _record_vlm_calls(monkeypatch)
    vision._vlm_query(_vlm_ctx(_accumulated_usage=usage), "Describe.", image_url=IMAGE_A, model=MAIN)
    assert calls == [MAIN] * may_ask  # the status alone tells that a server failure was not the image's own refusal
    ctx.messages, ctx.round_idx = _messages(IMAGE_A, IMAGE_B, IMAGE_C), 2
    assert loop._call_round_model(ctx)[0] is not None and provider.sent[1:] == [{DIGEST_C}, frozenset()]
    assert _left_out(ctx) == {DIGEST_A, DIGEST_B, DIGEST_C}


def test_a_new_task_sends_the_same_image_as_pixels_again(root):
    provider = _Provider(root, _refuse_images())
    assert loop._call_round_model(_round(root, provider))[0] is not None
    fresh = _Provider(root, lambda _n, _images: "ok")
    assert loop._call_round_model(_round(root, fresh))[0] is not None
    assert fresh.sent == [{DIGEST_A}]


def test_a_fresh_confirmed_yes_is_never_overwritten_by_a_refusal(root, monkeypatch):
    from ouroboros.provider_models import supports_vision
    from tests.test_image_capability_contract import RECORDED_ROWS, SEES, _receive_openrouter_catalog

    _receive_openrouter_catalog(monkeypatch, RECORDED_ROWS)
    before = capability_evidence._load(root).get(vr.EVIDENCE_NAMESPACE)
    assert supports_vision(SEES) is True
    monkeypatch.setenv("OUROBOROS_MODEL", SEES)
    provider = _Provider(root, _refuse_images(only=DIGEST_A))
    ctx = _round(root, provider)
    ctx.active_model = SEES
    assert loop._call_round_model(ctx)[0] is not None and provider.sent == [{DIGEST_A}, frozenset()]
    assert supports_vision(SEES) is True
    assert capability_evidence._load(root).get(vr.EVIDENCE_NAMESPACE) == before
    ctx.messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE_B}}]})
    ctx.round_idx = 2
    assert loop._call_round_model(ctx)[0] is not None and provider.sent[2:] == [{DIGEST_B}]


def test_a_refusal_belongs_to_its_account_not_to_every_account_of_the_model(root, monkeypatch):
    """Equal model strings with different accounts are different routes (``model_slots.route_binding``)."""
    from tests.test_llm_claudexor import MODEL as SUBSCRIPTION

    monkeypatch.setenv("OUROBOROS_MODEL", SUBSCRIPTION)  # Vision follows Main's source, with its own account.
    monkeypatch.setenv("OUROBOROS_MODEL_ACCOUNTS", json.dumps({"main": "main-a", "vision": "vision-b"}))
    assert vr.image_route_key(SUBSCRIPTION, "main").endswith("|main-a")
    assert vr.image_route_key(SUBSCRIPTION).endswith("|vision-b")
    usage: dict = {vr.REFUSED_IMAGES_KEY: {vr.image_route_key(SUBSCRIPTION, "main"): {DIGEST_A: {"status": 400}}}}
    main_send = vr.VisionRoutingContext(model=SUBSCRIPTION, llm=_Provider(root, None), accumulated_usage=usage)
    assert set(vr.refused_images(main_send)) == {DIGEST_A}, "the refusing account keeps its memory"
    refused_by = vr.refusal_check(usage, [DIGEST_A])
    assert refused_by(SUBSCRIPTION) == "", "the vision account never refused this image: it may still take it"
    on_main_account = vr.VisionRoutingContext(model=SUBSCRIPTION, llm=_Provider(root, None), accumulated_usage=usage,
                                              model_role="vision", model_account_override="main-a")
    assert set(vr.refused_images(on_main_account)) == {DIGEST_A}, "the same account through another role is that route"
    vr.record_image_refusal(usage, SUBSCRIPTION, [DIGEST_A], {"status": 400})  # now the vision account refused it too
    assert "refused this image" in refused_by(SUBSCRIPTION)
    # An API route has no account: a pin or a role never splits its memory.
    assert vr.image_route_key(MAIN, "main", "any-pin") == vr.image_route_key(MAIN)


def test_the_owners_live_account_choice_binds_the_refusal_memory(root, monkeypatch):
    """A task-only switch of the vision route's account (a wait card) is that route, as the send applies it."""
    from types import SimpleNamespace

    from ouroboros import model_wait
    from tests.test_llm_claudexor import MODEL as SUBSCRIPTION

    monkeypatch.setenv("OUROBOROS_MODEL", SUBSCRIPTION)
    monkeypatch.setenv("OUROBOROS_MODEL_ACCOUNTS", json.dumps({"vision": "vision-b"}))
    assert vr.image_route_key(SUBSCRIPTION).endswith("|vision-b")
    usage: dict = {}
    vr.record_image_refusal(usage, SUBSCRIPTION, [DIGEST_A], {"status": 400})  # the configured account refused it
    assert "refused this image" in vr.refusal_check(usage, [DIGEST_A])(SUBSCRIPTION)
    wait = SimpleNamespace(overrides={"vision": {"model": SUBSCRIPTION, "model_account_override": "vision-c"}})
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait)
    assert vr.refusal_check(usage, [DIGEST_A])(SUBSCRIPTION) == "", "the newly chosen account may take the image"
    vr.record_image_refusal(usage, SUBSCRIPTION, [DIGEST_B], {"status": 400})  # refused on the chosen account
    assert "refused this image" in vr.refusal_check(usage, [DIGEST_B])(SUBSCRIPTION)
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    assert vr.refusal_check(usage, [DIGEST_B])(SUBSCRIPTION) == "", "the configured account never refused it"


def test_a_resent_candidate_stays_in_the_bounded_image_registry(monkeypatch):
    monkeypatch.setattr(vr, "_CANDIDATE_IMAGES", {})
    monkeypatch.setattr(vr, "_CANDIDATE_IMAGES_KEPT", 3)
    payload = {"messages": _messages(IMAGE_A)}
    for key in ("a", "b", "c", "a", "d"):  # "a" is sent again (a 5xx series) before "d" arrives
        vr.note_candidate_images(key, payload)
    assert vr.candidate_images("a") == {DIGEST_A} and vr.candidate_images("b") is None
    assert list(vr._CANDIDATE_IMAGES) == ["c", "a", "d"]


def test_a_fallback_route_never_inherits_another_routes_refusal(root):
    usage: dict = {}
    vr.record_image_refusal(usage, MAIN, [DIGEST_A], {"status": 400})
    routing = vr.VisionRoutingContext(model=CAPTIONER, llm=_Provider(root, None), accumulated_usage=usage)
    assert vr.refused_images(routing) == {}
    assert vr.prepare_messages_for_send(_messages(IMAGE_A), routing=routing)[1]["content"][1]["image_url"]["url"] == IMAGE_A
    same_route = vr.VisionRoutingContext(model=MAIN, llm=_Provider(root, None), accumulated_usage=usage)
    assert IMAGE_A not in json.dumps(vr.prepare_messages_for_send(_messages(IMAGE_A), routing=same_route))


# ---------------------------------------------------------------------------
# VLM and caption calls: no silent retry; the refusing route is not offered the image again
# ---------------------------------------------------------------------------

URL = "https://example.invalid/x.png"


def test_vlm_refusal_is_typed_remembered_and_the_route_is_not_offered_that_image_again(root, monkeypatch):
    from ouroboros.tools import vision
    from tests.test_image_capability_contract import _child_image_refusal, _record_vlm_calls, _vlm_ctx

    usage: dict = {}
    calls = _record_vlm_calls(monkeypatch, error=_child_image_refusal(MAIN))
    first = vision._vlm_query(_vlm_ctx(_accumulated_usage=usage), "Describe.", image_url=URL, model=MAIN)
    assert calls == [MAIN] and "404" in first
    assert list(usage[vr.REFUSED_IMAGES_KEY][vr.image_route_key(MAIN)]) == [vr._url_digest(URL)]

    again = vision._vlm_query(_vlm_ctx(_accumulated_usage=usage), "Describe.", image_url=URL, model=MAIN)
    assert calls == [MAIN], "the explicit model refused this image: it is not called again"
    assert again.startswith("⚠️ VLM_NO_VISION_MODEL") and "refused this image earlier in the task (HTTP 404" in again

    vision._vlm_query(_vlm_ctx(_accumulated_usage=usage), "Describe.", image_url=URL + "?other", model=MAIN)
    assert calls == [MAIN, MAIN], "another image still goes to the same explicit model"

    # The next Main turn on that route does not resend the image either; another image goes as pixels.
    routing = vr.VisionRoutingContext(model=MAIN, llm=_Provider(root, None), accumulated_usage=usage)
    sent = vr.prepare_messages_for_send(_messages(URL, IMAGE_B), routing=routing)
    assert URL not in json.dumps(sent) and IMAGE_B in json.dumps(sent)


def test_a_caption_route_that_refused_an_image_is_not_asked_for_it_again(root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", CAPTIONER)
    refusal = _ProviderError(400)
    refusal.physical_attempt_capture = ua.PhysicalAttemptCapture(
        attempt_id="caption", model="openai/acme-captioner-1", provider="openai", state="unresolved",
        candidate_measurement_kind="canonical_json_v1", provider_status_code=400, provider_code="image_not_supported")
    asked: list = []

    class _Captioner(_Provider):
        def vision_query(self, _prompt, _images, **kwargs):
            asked.append(kwargs.get("model"))
            raise refusal

    usage: dict = {}
    routing = vr.VisionRoutingContext(model=MAIN, llm=_Captioner(root, None), accumulated_usage=usage)
    first = json.dumps(vr.prepare_messages_for_send(_messages(IMAGE_A), routing=routing))
    assert asked == [CAPTIONER] and "caption unavailable" in first
    second = json.dumps(vr.prepare_messages_for_send(_messages(IMAGE_A), routing=routing))
    assert asked == [CAPTIONER, MAIN], "the next candidate is asked, never the refusing route again"
    assert IMAGE_A not in second


def test_a_nano_retry_sends_under_the_refused_attempts_reply_allowance(tmp_path, monkeypatch):
    """The retry follows the overflow retry's allowance rule: its logical ceiling is the refused
    attempt's sent allowance, and its predicate admits at most that allowance, without the image."""
    from tests.test_loop_compaction import _candidate_request, _ctx, _failed_capture, _fit

    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "auto")
    context = _ctx(tmp_path, preferred="nano", mode="nano")
    vr.note_candidate_images("refused-with-image", {"messages": _messages(IMAGE_A)})
    vr.note_candidate_images("retry-text-only", {"messages": _messages()})
    vr.note_candidate_images("retry-with-image", {"messages": _messages(IMAGE_A)})
    failed = replace(_failed_capture(profile="owner_nano", mode="nano", reserve=20_000),
                     provider_status_code=400, candidate_raw_sha256="refused-with-image")
    checked = []

    def measure(ctx, **_kwargs):
        disposition = _fit(profile="owner_nano", mode="nano")
        loop._remember_main_fit(ctx, disposition)
        return disposition

    def dispatch(ctx, disposition, *, candidate_predicate=None, max_tokens=None, **_kwargs):
        if candidate_predicate is None:
            ctx.accumulated_usage["_last_llm_error_kind"] = "bad_request"
            return None, 0.0
        request = replace(_candidate_request(disposition, size=700, reserve=20_000), candidate_raw_sha256="retry-text-only")
        checked.append((max_tokens, candidate_predicate(request),
                        candidate_predicate(replace(request, max_completion_tokens=8_192)),
                        candidate_predicate(replace(request, max_completion_tokens=20_001)),
                        candidate_predicate(replace(request, candidate_raw_sha256="retry-with-image"))))
        return {"role": "assistant", "content": "seen as text", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)
    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: failed)
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: None)
    msg, _cost, mode = loop._call_round_model(context)
    assert msg["content"] == "seen as text" and mode == "nano"
    assert checked == [(20_000, True, True, False, False)]


class _Completion:
    def __init__(self, body):
        self.body = body

    def model_dump(self):
        return copy.deepcopy(self.body)


@pytest.mark.parametrize("model", [MAIN, "acme/never-listed-1"], ids=["direct-openai", "openrouter"])
def test_the_real_transport_records_the_sent_images_and_retries_without_them(root, monkeypatch, model):
    """Through the production send path: the finalized wire candidate names its images at the
    binding seam, the provider refuses it, and one text-only retry answers on the same route."""
    from types import SimpleNamespace

    from ouroboros import llm_fallback

    monkeypatch.setenv("OUROBOROS_MODEL", model)
    seen = []

    def create(**payload):
        carried = "QUFBQQ==" in json.dumps(payload.get("messages"))
        seen.append(carried)
        if carried:
            raise _ProviderError(400)
        return _Completion({"id": "c", "object": "chat.completion", "model": model.split("::")[-1], "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "seen as text"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})

    client = LLMClient()
    remote = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(client, "_get_remote_client", lambda _target: remote)
    monkeypatch.setattr(llm_fallback, "consume_stream", lambda response, **_kw: response)
    ctx = _round(root, client)
    ctx.active_model = model
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="t-img", root_task_id="t-img")):
        msg, _cost, _mode = loop._call_round_model(ctx)
    assert msg is not None and msg.get("content") == "seen as text"
    assert seen[0] is True and seen[-1] is False
    assert [list(images) for images in ctx.accumulated_usage[vr.REFUSED_IMAGES_KEY].values()] == [[DIGEST_A]]
    finals = list(_ledger(root).values())  # request-wire recovery may add refused attempts
    assert finals[-1] == "settled" and set(finals[:-1]) == {"unresolved"}


@pytest.mark.parametrize('code', ['content_filter', 'content_policy_violation'])
def test_typed_content_filter_keeps_same_round_image_retry(root, code):
    provider = _Provider(root, _refuse_images(lambda: _ProviderError(400, 'Image rejected', code)))
    ctx = _round(root, provider)
    result = loop._call_round_model(ctx)
    assert result is not None
    assert provider.sent == [{DIGEST_A}, frozenset()]
