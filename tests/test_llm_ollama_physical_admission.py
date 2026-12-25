"""Every physical send to a private compatible connection has its own decision (G7): a retry, a send after a slot
wait and a Settings Test are each decided by the read made for them, the decision that admitted a send is the one
its caller reports, and a redirect never carries a private chat elsewhere.

Synthetic transports and fake request dispatch only: no socket, endpoint, key or model is used.
"""
import asyncio
import json
import sys
import threading
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace

import httpx
import openai
import pytest

from tests._ollama import MESSAGES, TARGET, GatewayHTTP, LlamaCppHTTP, OllamaHTTP, _chat_completion
from tests._ollama import install_http as install_http
from tests._usage_store_testing import attempt_rows_in_start_order
from tests._usage_store_testing import root as root
from tests.test_llm_ollama_gateway import GATEWAY, MODEL, _shown, _store, _test_settings, _unstreamed_client
from tests.test_llm_ollama_gateway import world as world


def _answer(content):
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate(_chat_completion(content).json())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("meanwhile", ["unchanged", "another program named", "consent withdrawn", "ollama seen there"])
def test_a_repaired_resend_is_decided_by_its_own_read(install_http, world, tmp_path, asynchronous, meanwhile):
    """The call's read admits its first send by consent; the server refuses an optional parameter and the ladder
    resends at once, with no slot wait. That resend reads again: the owner's consent as it stands then and what the
    address shows then decide it. An unchanged admitted server still receives the repaired request."""
    from ouroboros import llm_ollama
    from ouroboros.llm import LLMClient
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld, note_ollama
    from ouroboros.llm_routing import resolve_target

    world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = GATEWAY
    gateway, cpp, named = GatewayHTTP(), LlamaCppHTTP(), []
    install_http(lambda request: (cpp if named else gateway)(request))
    target = resolve_target(MODEL, settings=world.settings)
    assert llm_ollama.is_ollama(target, before_send=True) is False
    sent = []

    def change():
        if meanwhile == "another program named":
            named.append(True)
        elif meanwhile == "consent withdrawn":  # the owner clears the box between the two sends
            world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = ""
        elif meanwhile == "ollama seen there":  # another connection's read at this address
            assert note_ollama({"base_url": GATEWAY}, "0.40.16", "/api/version+/api/ps+/api/show")

    def create(**candidate):
        sent.append(candidate)
        if len(sent) == 1:
            change()
            refusal = {"error": {"message": "Unsupported parameter: cache", "param": "cache"}}
            response = httpx.Response(400, json=refusal, request=httpx.Request("POST", GATEWAY + "/chat/completions"))
            raise openai.BadRequestError(refusal["error"]["message"], response=response, body=refusal)
        return _answer("repaired")

    async def create_async(**candidate):
        return create(**candidate)

    request = {"model": "mock-model", "messages": MESSAGES, "extra_body": {"cache": {"type": "ephemeral"}}}
    client = LLMClient()

    def run():
        from ouroboros import usage_accounting as ua

        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="resend", root_task_id="resend")):
            if asynchronous:
                return asyncio.run(client._create_chat_completion_with_retries_async(create_async, request, target))
            return client._create_chat_completion_with_retries(create, request, target)

    if meanwhile in ("consent withdrawn", "ollama seen there"):
        with pytest.raises(UnidentifiedRouteWithheld) as withheld:
            run()
        assert withheld.value.code == {"consent withdrawn": "ollama_guard_consent",
                                       "ollama seen there": "ollama_guard_held"}[meanwhile]
        assert len(sent) == 1, "the repaired request was not sent"
        assert "nothing was sent" in withheld.value.route_caution, "the round hears why, in the refusal's own words"
        assert "by your consent" in withheld.value.route_caution_used[0], "and of the route the first send used"
        rows = attempt_rows_in_start_order(tmp_path)
        assert len(rows) == 2 and rows[-1]["state"] == "released", "and its prepared attempt is given back"
    else:
        assert run().choices[0].message.content == "repaired"
        assert len(sent) == 2 and "cache" not in (sent[1].get("extra_body") or {})
        assert "by your consent" in target["route_caution"], "the call keeps the caution of its first send"
    reads = [path for method, path in gateway.paths + cpp.paths if path == "/api/version"]
    assert len(reads) == 2, "the call's read decided the first send, the resend read again"
    assert all(request.headers.get("authorization") == "Bearer key-one"
               for request in gateway.requests if request.method == "GET"), "each read carries the connection's key"


def _queue_once(monkeypatch, tmp_path, during):
    """The next send waits once for its model slot; ``during`` runs while it waits."""
    from ouroboros import model_concurrency as slots

    take, queued = slots._Waiter.step, []

    def wait_once(waiter):
        if not queued:
            queued.append(waiter)
            during()
            return False
        return take(waiter)

    monkeypatch.setattr(slots._Waiter, "step", wait_once)
    monkeypatch.setattr(slots, "_queue_root", lambda: tmp_path / "slots")
    monkeypatch.setattr(slots, "_cap", lambda local: 1)
    return queued


def _accounting_waits(monkeypatch, during):
    """The next send's slot is free: only the accounting of its dispatch waits, and ``during`` runs then."""
    from ouroboros import _usage_wait, model_concurrency, usage_accounting as ua

    monkeypatch.setattr(model_concurrency, "_cap", lambda _local: 0)
    mark = ua.mark_dispatched

    def mark_after_wait(*args, **kwargs):
        _usage_wait._note_presend_wait()  # as on contention, without a real wait or competing writer
        during()
        return mark(*args, **kwargs)

    monkeypatch.setattr(ua, "mark_dispatched", mark_after_wait)


@pytest.mark.parametrize("expired", [False, True], ids=["sent", "deadline-during-reread"])
def test_a_settings_test_reports_the_decision_its_physical_send_was_made_by(
        install_http, monkeypatch, tmp_path, expired):
    """llama.cpp names itself to the Test's read, then stops answering its metadata while the Test waits for its
    slot: the read after the wait finds no program, the draft's consent admits the send, and the answer says so."""
    import ouroboros.gateway.models as provider_api
    from ouroboros.llm_ollama_guard import CHECKS, PRIOR_ROUTES, TEST_CAUTION, TOLD

    cpp, gateway, closed = LlamaCppHTTP(), GatewayHTTP(), []
    def handle(request):
        if expired and closed and request.url.path == "/api/version":
            assert queued[0].acquired, "the deadline passes during the post-slot read, not while waiting"
            queued[0].until = float("-inf")
        return (gateway if closed else cpp)(request)

    install_http(handle)
    queued = _queue_once(monkeypatch, tmp_path, lambda: closed.append(True))
    result = provider_api._run_provider_test_with_settings("openai-compatible", _test_settings(
        OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED="http://draft.lan/v1"))
    if expired:
        assert not result["ok"] and "The request was not sent." in result["error"], result
        assert "after a slot was acquired" in result["error"], result
        assert "caution" not in result and not gateway.chats, result
    else:
        assert queued and result == {"ok": True, "caution": TEST_CAUTION}, result
        assert gateway.chats == ["/v1/chat/completions"]
    assert ("POST", "/v1/chat/completions") not in cpp.paths
    assert not {PRIOR_ROUTES, CHECKS, TOLD} & set(_store()), "the Test admitted and recorded nothing"


def test_a_settings_test_names_what_kept_its_send_back(install_http, world):
    """``code`` with a failed Test whose compatible send was withheld; none for a pass or another failure."""
    import ouroboros.gateway.models as provider_api

    def test(**more):
        return provider_api._run_provider_test_with_settings("openai-compatible", _test_settings(**more))

    consent = "http://draft.lan/v1"
    gateway = install_http(GatewayHTTP())
    assert test()["code"] == "ollama_guard_consent" and gateway.chats == []
    assert "code" not in test(OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED=consent)
    install_http(GatewayHTTP(chat=lambda request: httpx.Response(401, json={"error": {"message": "bad key"}})))
    assert test(OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED=consent) == {
        "ok": False, "error": "Invalid key", "caution": "Server type not confirmed: Ouroboros cannot tell whether "
                                                      "it keeps the whole history."}
    native = OllamaHTTP()
    install_http(lambda request: httpx.Response(200, json={"version": "0.12.5"})
                 if request.url.path == "/api/version" else native(request))
    old = test(OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED=consent)
    assert old["code"] == "ollama_guard_unavailable" and "Upgrade to 0.12.6" in old["error"] and native.posts == []
    silent = install_http(GatewayHTTP(httpx.Response(401, text="no")))
    assert test(OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED=consent)["code"] == "ollama_guard_held" and silent.chats == []


def test_the_first_use_is_shown_after_a_retried_empty_reply_and_told_only_when_shown(
        install_http, world, tmp_path, monkeypatch):
    """The first reply on an unnamed route is empty and retried: the caution of that first use still reaches the
    round's line, whatever the retry answers, and counts as told only once a line carried it."""
    from ouroboros import loop_llm_call
    from ouroboros.llm_ollama_guard import TOLD
    from ouroboros.loop_transport import emit_route_notice

    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *args, **kwargs: True)
    client = _unstreamed_client(monkeypatch)
    world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = GATEWAY
    replies = iter(["", "after the retry", "next task"])
    server = install_http(GatewayHTTP(chat=lambda request: _chat_completion(next(replies))))

    def call(usage):
        message, _ = loop_llm_call.call_llm_with_retry(client, MESSAGES, MODEL, None, "low", 3, tmp_path / "logs",
                                                       "root", 1, None, usage, initial_messages=MESSAGES)
        return message

    usage = {}
    assert call(usage)["content"] == "after the retry" and len(server.chats) == 2
    assert TOLD not in _store(), "nothing counts as told before a line carries it"
    emit_route_notice(usage, None)  # a round with no line keeps the words
    assert TOLD not in _store()
    words = _shown(usage)
    assert "did not show which program" in words and "by your consent" in words and len(_store()[TOLD]) == 1
    later = {}
    assert call(later)["content"] == "next task" and _shown(later) is None, "a told route is not told again"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_private_chat_is_never_carried_to_a_redirect_destination(install_http, world, asynchronous):
    asked = []

    def server(request):
        asked.append(request.url.host)
        if request.url.host != "gateway.lan":
            pytest.fail("the redirect destination received the chat")
        if request.method == "POST":
            return httpx.Response(307, headers={"Location": "http://elsewhere.lan/v1/chat/completions"})
        return GatewayHTTP()(request)

    install_http(server)
    world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = GATEWAY
    with pytest.raises(Exception):
        world(asynchronous=asynchronous)
    assert set(asked) == {"gateway.lan"}


def test_a_public_compatible_route_is_read_and_held_by_nothing(install_http, world):
    """The contrast: a public endpoint gets no metadata read, no admission and keeps its client's redirects."""
    from ouroboros.llm_routing import resolve_target

    public = "https://api.example.com/v1"
    world.settings.update(OPENAI_COMPATIBLE_BASE_URL=public)
    assert "follow_redirects" not in resolve_target(MODEL, settings=world.settings)
    assert resolve_target(MODEL, settings={**world.settings, "OPENAI_COMPATIBLE_BASE_URL": GATEWAY})[
        "follow_redirects"] is False
    seen = []

    def server(request):
        seen.append((request.method, request.url.path))
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(307, headers={"Location": "https://api.example.com/v2/chat/completions"})
        return _chat_completion("public")

    install_http(server)
    assert world()[0]["content"] == "public"
    assert seen == [("POST", "/v1/chat/completions"), ("POST", "/v2/chat/completions")], "no read, redirect as before"


def test_a_private_connection_without_its_key_is_asked_nothing(install_http):
    from ouroboros import llm_ollama

    install_http(lambda request: pytest.fail(f"asked {request.url}"))
    target = {**TARGET, "base_url": GATEWAY, "api_key": "", "keyless": False}
    assert llm_ollama.is_ollama(target, before_send=True) is False and "ollama_checked" not in target


def test_a_connections_own_read_records_what_it_found_again(install_http, world):
    """Settings' check follows this connection's own reads: Ollama found again after a read that named nothing, the
    program that replaced it, and an Ollama too old for its guard, with its version."""
    from ouroboros.llm_ollama import OllamaUpgradeRequired
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld

    def checked():
        [row] = _store()["compatible_checks"].values()
        return row["type"], row.get("version", "")

    install_http(OllamaHTTP())
    assert world()[0]["content"] == "391" and checked() == ("ollama", "0.40.16")
    install_http(GatewayHTTP(httpx.Response(403, text="Forbidden")))
    with pytest.raises(UnidentifiedRouteWithheld):
        world()
    assert checked() == ("unknown", "")
    install_http(OllamaHTTP())
    assert world()[0]["content"] == "391" and checked() == ("ollama", "0.40.16"), "found again natively"
    cpp = install_http(LlamaCppHTTP())
    message, usage = world()
    assert message["content"] == "from llama.cpp" and "no longer answers as Ollama" in usage["route_notice"]
    assert checked() == ("llama.cpp", "") and cpp.paths.count(("GET", "/api/version")) == 1, "one read, one send"
    native = OllamaHTTP()
    install_http(lambda request: httpx.Response(200, json={"version": "0.12.5"})
                 if request.url.path == "/api/version" else native(request))
    with pytest.raises(OllamaUpgradeRequired):
        world()
    assert checked() == ("ollama", "0.12.5") and native.posts == []


@pytest.mark.parametrize("basis,asynchronous", [
    ("native", False), ("native", True), ("already retired", False), ("independent", False),
    ("manual plan", False), ("manual cap", False), ("smaller owner cap", False),
    ("fresh compatible", False), ("different alias", False),
])
def test_replacing_ollama_retires_only_its_old_reply_room(install_http, world, monkeypatch, basis, asynchronous):
    from ouroboros import context_fit, llm_attempt, response_limits, usage_accounting as ua
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm import LLMClient
    from tests._context_fit_fixtures import _proven

    old, asked, prompt = 524_288, 393_216, 30_000
    native = install_http(OllamaHTTP(window=old))
    assert world()[0]["content"] == "391"
    [scope] = _store()["main_windows"]
    assert _store()["main_windows"][scope]["reads"][0]["tokens"] == old

    manual = basis.startswith("manual")
    fresh = basis == "fresh compatible"
    independent = WindowLimit(196_608 if basis == "smaller owner cap" else old, "total", "owner_ack",
                              acceptance_can_raise=False)
    total = WindowLimit(262_144 if fresh else old, "total", "user_setting" if manual else "server_metadata")
    declared = (total, independent) if basis in {"independent", "smaller owner cap"} else (total,)
    record = WindowRecord(scope, total=total, reserve=MAIN_REPLY_RESERVE_TOKENS, declared=declared,
                          load=None if fresh else old if manual else 0,
                          load_cap=independent if basis == "manual cap" else None)
    context = replace(_proven(total.tokens, window_observation_fp=scope), window_record=record,
                      capacity_total_tokens=record.admitted_equivalent, requested_load_window=record.load)
    expected = MAIN_REPLY_RESERVE_TOKENS if basis == "different alias" else 142_032  # 196,608 - 30,000 - 24,576
    buffer = old if basis == "smaller owner cap" else 196_608
    monkeypatch.setattr(context_fit, "bounded_prompt_tokens_for_payload", lambda _body, _fallback: prompt)
    monkeypatch.setattr(response_limits, "response_limit_for_target", lambda _target: response_limits.ResponseLimit(
        asked, "asserted", "owner_ack"))

    cpp, posted = LlamaCppHTTP(), []

    def replacement(request):
        response = cpp(request)
        if request.url.path == "/props":
            data = response.json()
            data["default_generation_settings"]["n_ctx"] = buffer
            data["model_alias"] = "different-model" if basis == "different alias" else "mock-model"
            return httpx.Response(200, json=data)
        if request.method == "POST":
            posted.append(json.loads(request.content))
            assert posted[-1]["max_tokens"] + prompt <= buffer
        return response

    install_http(replacement)
    already_retired = fresh or basis == "already retired"
    if already_retired:
        assert world()[0]["content"] == "from llama.cpp"
        cpp.paths.clear()
        posted.clear()

    client = LLMClient()
    target = client._resolve_remote_target(MODEL)
    assert llm_attempt.recipient_scope(target) == scope
    with ua.bind_physical_attempt_context(context):
        if asynchronous:
            message, usage = asyncio.run(client.chat_async(MESSAGES, model=MODEL, max_tokens=asked))
        else:
            message, usage = client.chat(MESSAGES, model=MODEL, max_tokens=asked)
        assert ua.current_physical_attempt_context() is context and context.window_record is record
    assert message["content"] == "from llama.cpp" and "no longer answers as Ollama" in usage["route_notice"]
    assert len(native.posts) == len(posted) == 1 and posted[0]["max_tokens"] == expected
    assert not _store()["main_windows"][scope].get("reads"), "the replacement's reply bound is not a saved load"
    reads = [path for method, path in cpp.paths if method == "GET"]
    assert reads == (["/api/version", "/props"] if already_retired else ["/api/version", "/api/ps", "/props"])


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("boundary,initial,current,raised,withheld", [
    pytest.param("slot", 524_288, 196_608, True, True, id="slot-shrinks"),
    pytest.param("ledger", 524_288, 196_608, True, True, id="ledger-shrinks"),
    pytest.param("ledger", 0, 196_608, True, True, id="ledger-first-window"),
    pytest.param("retry", 524_288, 196_608, True, True, id="retry-shrinks"),
    pytest.param("slot", 524_288, 524_288, True, False, id="unchanged"),
    pytest.param("slot", 524_288, 450_000, True, False, id="smaller-but-fits"),
    pytest.param("slot", 524_288, 131_072, False, False, id="ordinary-cap"),
])
def test_replacement_window_revalidates_the_sealed_chat(
        install_http, world, root, monkeypatch, asynchronous, boundary, initial, current, raised, withheld):
    """The slot, accounting wait or wire retry re-reads an Ollama replacement after it sealed a candidate."""
    from pathlib import Path

    from ouroboros import _usage_wait, context_fit, llm_attempt, llm_ollama, model_concurrency, response_limits
    from ouroboros import usage_accounting as ua
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS, MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm import LLMClient
    from tests._context_fit_fixtures import _proven

    large, reply = 524_288, 393_216 if raised else MAIN_REPLY_CEILING_TOKENS
    client = LLMClient()
    target = client._resolve_remote_target(MODEL)
    assert (scope := llm_attempt.recipient_scope(target))
    install_http(OllamaHTTP(window=large))
    assert llm_ollama.is_ollama(target, before_send=True)  # a saved native identity, with no chat attempt yet

    total = WindowLimit(large, "total", "server_metadata")
    independent = WindowLimit(large, "total", "owner_ack", acceptance_can_raise=False)
    record = WindowRecord(scope, total=total, reserve=MAIN_REPLY_RESERVE_TOKENS, load=0,
                          declared=(total,) if initial else (total, independent))
    context = replace(_proven(large, window_observation_fp=scope), window_record=record, requested_load_window=0)
    monkeypatch.setattr(context_fit, "bounded_prompt_tokens_for_payload", lambda _body, _fallback: 30_000)
    monkeypatch.setattr(response_limits, "response_limit_for_target", lambda _target: response_limits.ResponseLimit(
        reply, "asserted", "owner_ack"))

    cpp, windows, posted = LlamaCppHTTP(), [], []
    late = False

    def change():
        nonlocal late
        late = True

    def replacement(request):
        response = cpp(request)
        if request.url.path == "/props":
            windows.append(current if late else initial)
            data = response.json()
            data["default_generation_settings"]["n_ctx"] = windows[-1] or large
            data["model_alias"] = "mock-model" if windows[-1] else "other-model"
            return httpx.Response(200, json=data)
        if request.url.path == "/v1/chat/completions":
            posted.append(json.loads(request.content))
            if boundary == "retry" and len(posted) == 1:
                assert posted[0]["temperature"] == 0.37
                change()
                return httpx.Response(400, json={"error": {"message": "Unsupported parameter: temperature",
                                                          "param": "temperature"}})
        return response

    install_http(replacement)
    if boundary == "slot":
        _queue_once(monkeypatch, root, change)
    else:  # neither ledger-only nor wire repair needs a slot
        monkeypatch.setattr(model_concurrency, "enabled", lambda _engine: False)
    if boundary == "ledger":
        mark = ua.mark_dispatched

        def mark_after_wait(*args, **kwargs):
            # The generation changes as on contention, without a real wait or competing writer.
            _usage_wait._note_presend_wait()
            change()
            return mark(*args, **kwargs)

        monkeypatch.setattr(ua, "mark_dispatched", mark_after_wait)

    def call():
        kwargs = dict(messages=MESSAGES, model=MODEL, max_tokens=reply, stream=False,
                      temperature=0.37 if boundary == "retry" else None)
        return asyncio.run(client.chat_async(**kwargs)) if asynchronous else client.chat(**kwargs)

    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="replacement", root_task_id="replacement")), \
            ua.bind_physical_attempt_context(context):
        if withheld:
            with pytest.raises(llm_ollama.OllamaRouteUnsettledError) as refused:
                call()
            assert refused.value.code == "ollama_route_unsettled" and str(current) in str(refused.value)
            capture = refused.value.physical_attempt_capture
        else:
            assert call()[0]["content"] == "from llama.cpp"
        assert ua.current_physical_attempt_context() is context and context.window_record is record

    *earlier, row = attempt_rows_in_start_order(root)
    assert len(earlier) == (boundary == "retry") and windows == [initial, current]
    manifest = json.loads(Path(row["candidate_manifest_ref"]["path"]).read_text())
    assert row["attempt_id"] == manifest["call_id"]
    assert row["candidate_raw_sha256"] == manifest["candidate_raw_sha256"]
    if withheld:
        assert len(posted) == len(earlier), "no POST of the withheld copy"
        assert row["state"] == capture.state == "released" and row.get("cost_usd") is None
        assert row["attempt_id"] == capture.attempt_id and capture.max_completion_tokens == reply
        assert row["candidate_raw_sha256"] == capture.candidate_raw_sha256
    else:
        sent, = posted
        assert row["state"] == "settled" and sent["max_tokens"] == reply and sent["messages"] == MESSAGES


@pytest.mark.parametrize("basis,asynchronous", [
    ("cold", False), ("cold", True), ("loaded", False), ("independent", False),
])
def test_replacing_compatible_with_ollama_retires_only_its_old_reply_room(
        install_http, world, monkeypatch, basis, asynchronous):
    from ouroboros import context_fit, llm_attempt, response_limits, usage_accounting as ua
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm import LLMClient
    from tests._context_fit_fixtures import _proven

    old, asked, current = 524_288, 393_216, 196_608
    client = LLMClient()
    scope = llm_attempt.recipient_scope(client._resolve_remote_target(MODEL))
    assert scope
    total = WindowLimit(old, "total", "server_metadata")
    owner = WindowLimit(current, "total", "owner_ack", acceptance_can_raise=False)
    declared = (total, owner) if basis == "independent" else (total,)
    # A compatible fit survives the program change at the same address, with no native load marker.
    record = WindowRecord(scope, total=total, reserve=MAIN_REPLY_RESERVE_TOKENS, declared=declared)
    context = replace(_proven(old, window_observation_fp=scope), window_record=record,
                      capacity_total_tokens=record.admitted_equivalent)
    monkeypatch.setattr(context_fit, "bounded_prompt_tokens_for_payload", lambda _body, _fallback: 30_000)
    monkeypatch.setattr(response_limits, "response_limit_for_target", lambda _target: response_limits.ResponseLimit(
        asked, "asserted", "owner_ack"))
    native = install_http(OllamaHTTP(window=current, loaded=basis == "loaded"))
    with ua.bind_physical_attempt_context(context):
        if asynchronous:
            message, _usage = asyncio.run(client.chat_async(MESSAGES, model=MODEL, max_tokens=asked))
        else:
            message, _usage = client.chat(MESSAGES, model=MODEL, max_tokens=asked)
        assert ua.current_physical_attempt_context() is context and context.window_record is record
    assert message["content"] == "391" and len(native.posts) == 1
    sent = native.posts[0]
    expected = MAIN_REPLY_RESERVE_TOKENS if basis == "cold" else 142_032
    assert sent["options"]["num_predict"] == expected and "num_ctx" not in sent["options"]
    assert sent["messages"] == MESSAGES and sent["truncate"] is False and sent["shift"] is False
    assert native.gets == ["/api/version", "/api/ps", "/api/version", "/api/ps", "/api/ps"]


def test_a_route_switch_to_an_old_ollama_leaves_the_refusal_to_its_send(monkeypatch):
    """A configured route on an Ollama too old for its guard is one route's failure: the switch keeps unknown evidence
    (the send's own read then refuses it before any generation, typed as a bad request no repeat retries), and the
    walk to the next configured route is not fenced by it."""
    from types import SimpleNamespace
    from ouroboros import context, context_fit, loop_model_call
    from ouroboros.llm_ollama import OllamaUpgradeRequired
    from ouroboros.loop_llm_call import classify_llm_exception

    refusal = OllamaUpgradeRequired("Ollama 0.12.5 can silently truncate history. Upgrade to 0.12.6 or later.")

    class UnknownEvidence(BaseException):
        """Stops the switch where it takes unknown evidence."""

    def ask(task, *, allow_fetch):
        raise refusal

    def unknown(task):
        raise UnknownEvidence(task)

    monkeypatch.setattr(context, "_context_fit_route", ask)
    monkeypatch.setattr(context_fit, "_failed_route_evidence", unknown)
    plan = SimpleNamespace(max_projection=None, low_projection=None, core_sha256="", model_role="main")
    with pytest.raises(UnknownEvidence):
        loop_model_call._rebind_context_fit_plan(plan, SimpleNamespace(_ctx=SimpleNamespace()), [],
                                                 model="openai-compatible::old", use_local=False, tool_schemas=[])
    verdict = classify_llm_exception(refusal)
    assert (verdict.kind, verdict.retry_same_request) == ("bad_request", False)
    assert not loop_model_call._walk_fenced(SimpleNamespace(), {"_last_llm_error_kind": verdict.kind})


def test_a_round_hears_both_the_route_its_first_send_used_and_why_a_later_one_was_withheld(install_http, tmp_path):
    """A call whose first send went on an unnamed route by consent and whose repaired resend was then withheld says
    both, each once: the first use, and the refusal's own words."""
    from types import SimpleNamespace
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.loop_llm_call import call_llm_with_retry
    from ouroboros.loop_transport import emit_route_notice

    refusal = UnidentifiedRouteWithheld("ollama_guard_consent", "The server at http://gateway.lan:8080 does not show "
                                        "which program it runs ...; nothing was sent.")
    refusal.route_caution_used = ("The server at http://gateway.lan:8080 did not show which program it runs. "
                                  "This request uses OpenAI-compatible /v1 by your consent ...", "route-digest")

    def chat(**kwargs):
        raise refusal

    usage, said = {}, []
    message, _ = call_llm_with_retry(SimpleNamespace(chat=chat), MESSAGES, MODEL, None, "low", 3, tmp_path / "logs",
                                     "root", 1, None, usage, initial_messages=MESSAGES)
    emit_route_notice(usage, said.append)
    assert message is None and len(said) == 2
    assert "by your consent" in said[0] and "nothing was sent" in said[1]


def test_an_accounting_wait_outlives_the_prepared_verdict_and_the_send_reads_again(install_http, world, monkeypatch):
    """The read just before the call admits its first send; ledger contention then delays a later dispatch and
    the owner withdraws consent during that wait. The delayed send re-reads — the verdict expired with the wait
    it did not survive — while an undelayed send keeps the decision its own read made."""
    from ouroboros import _usage_wait, llm_ollama, model_concurrency
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.llm_routing import resolve_target

    monkeypatch.setattr(model_concurrency, "_cap", lambda _local: 0)
    monkeypatch.setattr(_usage_wait, "_PRESEND_WAIT_GENERATION", 0)
    world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = GATEWAY
    server = install_http(GatewayHTTP())

    def resolve(_route):
        return resolve_target(MODEL, settings=world.settings)

    def reads():
        return sum(1 for _method, path in server.paths if path == "/api/version")

    target = resolve_target(MODEL, settings=world.settings)
    assert llm_ollama.is_ollama(target, before_send=True) is False
    before, sent = reads(), []
    llm_ollama.limit_compatible_send(target, lambda: sent.append(1), resolve=resolve)()
    assert sent == [1] and reads() == before, "an undelayed send keeps the verdict its own read made"

    delayed = resolve_target(MODEL, settings=world.settings)
    assert llm_ollama.is_ollama(delayed, before_send=True) is False  # the verdict is prepared under the consent
    world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = ""    # withdrawn before the physical dispatch
    _usage_wait._note_presend_wait()                                 # ... which the ledger contention delays
    with pytest.raises(UnidentifiedRouteWithheld) as withheld:
        llm_ollama.limit_compatible_send(delayed, lambda: sent.append(1), resolve=resolve)()
    assert withheld.value.code == "ollama_guard_consent" and len(sent) == 1, "the expired verdict admits nothing"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("meanwhile", ["unchanged", "consent withdrawn"])
def test_a_pinned_send_reads_its_consent_again_by_the_name_it_was_approved_for(
        install_http, world, tmp_path, monkeypatch, asynchronous, meanwhile):
    """A routing pin admits one spelling of its model and one recipient. The read after a slot wait resolves that
    spelling, so ``@default`` keeps the owner's consent there; a consent withdrawn during the wait still withholds
    the send."""
    from ouroboros import routing_policy
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.llm_routing import resolve_target, target_connection_identity

    for name in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)  # the pin refuses an account the SDK would add by itself
    model = "openai-compatible@default::mock-model"
    world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = GATEWAY
    server = install_http(GatewayHTTP())
    recipient = dict(zip(("provider", "connection", "endpoint", "account"),
                         target_connection_identity(resolve_target(model))), sdk_account={})

    def change():
        if meanwhile == "consent withdrawn":
            world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = ""

    queued = _queue_once(monkeypatch, tmp_path, change)
    with routing_policy._dispatch({"model": model, "use_local": False}, recipient, role="lead"):
        if meanwhile == "unchanged":
            assert world(model, asynchronous=asynchronous)[0]["content"] == "from the gateway"
            assert server.chats == ["/v1/chat/completions"]
        else:
            with pytest.raises(UnidentifiedRouteWithheld) as withheld:
                world(model, asynchronous=asynchronous)
            assert withheld.value.code == "ollama_guard_consent" and server.chats == []
    assert queued, "the send waited for its slot, so its route was read again"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("wait,meanwhile,reason", [
    ("slot", "recipient replaced", "changed"), ("accounting", "recipient replaced", "changed"),
    ("slot", "disabled", "disabled"), ("accounting", "removed", "missing"),
])
def test_a_connection_lost_while_its_send_waited_is_asked_nothing_more(
        install_http, world, root, monkeypatch, asynchronous, wait, meanwhile, reason):
    """The read after a wait starts with the connection itself, by the name the send was made for. One that is no
    longer the recipient a routing pin admits, or that the owner disabled or removed, refuses the send as that: the
    address it was prepared for gets no metadata read and no chat, and the attempt the ledger held as dispatched is
    released."""
    from contextlib import nullcontext

    from ouroboros import routing_policy, usage_accounting as ua
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target, target_connection_identity

    for name in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)  # the pin refuses an account the SDK would add by itself
    model = "openai-compatible@lab::mock-model"
    lab = {"kind": "openai-compatible", "name": "lab", "base_url": GATEWAY, "api_key": "key-one",
           "continue_unconfirmed": GATEWAY}
    world.settings["OUROBOROS_CONNECTIONS"] = [lab]
    server, asked, pin = install_http(GatewayHTTP()), [], nullcontext()
    if meanwhile == "recipient replaced":
        recipient = dict(zip(("provider", "connection", "endpoint", "account"),
                             target_connection_identity(resolve_target(model))), sdk_account={})
        pin = routing_policy._dispatch({"model": model, "use_local": False}, recipient, role="lead")

    def change():
        asked.append(len(server.paths))
        if meanwhile == "recipient replaced":  # consented to there as well: the recipient alone decides
            lab.update(base_url="http://elsewhere.lan/v1", continue_unconfirmed="http://elsewhere.lan/v1")
        elif meanwhile == "disabled":
            lab["enabled"] = False
        else:
            world.settings["OUROBOROS_CONNECTIONS"] = []

    if wait == "slot":
        _queue_once(monkeypatch, root, change)
    else:
        _accounting_waits(monkeypatch, change)

    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="lost", root_task_id="lost")), pin, \
            pytest.raises(ConnectionUnavailable) as refused:
        world(model, asynchronous=asynchronous)
    assert (refused.value.code, refused.value.reason) == ("connection_unavailable", reason)
    assert asked == [len(server.paths)] and server.chats == [], "nothing was asked after the wait"
    [row] = attempt_rows_in_start_order(root)
    assert row["state"] == "released" and row.get("cost_usd") is None


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("withdrawn", ["", "waiting", "first-read", "last-read"], ids=lambda when: when or "stands")
@pytest.mark.parametrize("wait,before,after,last_read", [
    pytest.param("slot", OllamaHTTP, OllamaHTTP, "/api/ps", id="native"),
    pytest.param("slot", GatewayHTTP, GatewayHTTP, "/api/v0/models", id="compatible"),
    pytest.param("accounting", GatewayHTTP, GatewayHTTP, "/api/v0/models", id="accounting"),
    pytest.param("slot", OllamaHTTP, LlamaCppHTTP, "/props", id="replaced"),
])
def test_a_send_that_waited_asks_its_caller_before_its_server_and_again_before_the_chat(
        install_http, world, root, monkeypatch, asynchronous, wait, before, after, last_read, withdrawn):
    """A caller that withdrew while its send waited leaves the server unasked. One that withdraws during the first
    read after the wait gets no second one, and during the last no chat. When those reads find llama.cpp in Ollama's
    place, the request goes on over ``/v1`` with their verdict and a slot free at once; its call has waited all the
    same."""
    from ouroboros import usage_accounting as ua
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission

    world.settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] = GATEWAY
    servers, paths, waited, asked = (before(), after()), [], [], []

    def handle(request):
        paths.append(request.url.path)
        return servers[bool(waited)](request)

    def admission():
        asked.append(len(paths))
        read = paths[waited[0]:]
        if {"waiting": True, "first-read": read, "last-read": last_read in read}.get(withdrawn):
            raise LinkedRowsWithheld("withdrawn")

    install_http(handle)
    if wait == "slot":
        _queue_once(monkeypatch, root, lambda: waited.append(len(paths)))
    else:
        _accounting_waits(monkeypatch, lambda: waited.append(len(paths)))
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="waited", root_task_id="waited")), \
            with_queue_wait_admission(admission):
        if withdrawn:
            with pytest.raises(LinkedRowsWithheld):
                world(asynchronous=asynchronous)
        else:
            assert world(asynchronous=asynchronous)[0]["content"] == {
                OllamaHTTP: "391", GatewayHTTP: "from the gateway", LlamaCppHTTP: "from llama.cpp"}[after]
    chats = [index for index, path in enumerate(paths) if path in ("/api/chat", "/v1/chat/completions")]
    assert len(chats) == (0 if withdrawn else 1)
    reached = chats[0] if chats else len(paths)  # the requests made when the chat was sent or withheld
    read = paths[waited[0]:reached]
    if withdrawn in ("waiting", "first-read"):
        assert len(read) == {"waiting": 0, "first-read": 1}[withdrawn], "no request follows its caller's withdrawal"
    else:
        assert read[-1] == last_read, "only the chat was left to send or withhold"
    assert set(asked) == set(range(waited[0], reached + 1)), "asked before each read after the wait and before the chat"
    *_, last = attempt_rows_in_start_order(root)
    assert last["state"] == ("released" if withdrawn else "settled")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("wait_entries", [0, 1, 2])
def test_prepared_verdict_follows_accounting_wait_order_with_equal_clock_ticks(monkeypatch, asynchronous, wait_entries):
    from types import SimpleNamespace

    from ouroboros import _usage_wait, llm_attempt, llm_ollama, model_concurrency

    clock = SimpleNamespace(monotonic=lambda: 42.0)
    monkeypatch.setattr(_usage_wait, "time", clock)
    monkeypatch.setattr(llm_ollama, "time", clock)
    monkeypatch.setattr(_usage_wait, "_PRESEND_WAIT_GENERATION", 0)
    monkeypatch.setattr(model_concurrency, "_cap", lambda _local: 0)
    calls = []
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: calls.append("check"))

    def read_verdict(_target, _resolve):
        calls.append("read")
        return "fresh", "test"

    async def off_loop(callback):
        calls.append("off-loop")
        return callback()

    def send():
        calls.append("send")
        return "answer"

    async def send_async():
        return send()

    monkeypatch.setattr(llm_ollama, "_read_verdict", read_verdict)
    monkeypatch.setattr(_usage_wait, "presend_off_loop", off_loop)
    target = {"ollama_checked": True}
    _usage_wait._note_presend_wait()  # An earlier entry does not expire subsequently prepared work.
    llm_ollama._set_verdict(target, ("prepared", "test"))
    dispatch = llm_ollama.limit_compatible_send(target, send_async if asynchronous else send)
    generation = _usage_wait.presend_wait_generation()
    for entry in range(1, wait_entries + 1):
        _usage_wait._note_presend_wait()
        assert _usage_wait.presend_wait_generation() == generation + entry

    assert (asyncio.run(dispatch()) if asynchronous else dispatch()) == "answer"
    expected = ["off-loop"] if asynchronous and wait_entries else []
    if wait_entries:
        expected.append("read")
    assert calls == [*expected, "check", "send"]
    assert target["route_caution"] == ("fresh" if wait_entries else "prepared")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_stale_compatible_verdict_must_be_refreshed_inside_the_admission_deadline(monkeypatch, tmp_path, asynchronous):
    from types import SimpleNamespace

    from ouroboros import _usage_wait, llm_attempt, llm_ollama
    from ouroboros import model_concurrency as slots

    clock = [42.0]
    queue_root = tmp_path / "slots"
    monkeypatch.setattr(slots, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))
    monkeypatch.setattr(slots, "_queue_root", lambda: queue_root)
    monkeypatch.setattr(slots, "_cap", lambda _local: 1)
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    monkeypatch.setattr(_usage_wait, "_PRESEND_WAIT_GENERATION", 0)

    def reread(*_):
        # Acquisition was immediate; the refreshed metadata arrives too late.
        assert len(list(queue_root.glob("*/*.slot"))) == 1
        clock[0] = 44.0
        return "allowed on the refreshed route", "test"

    def send():
        pytest.fail("the stale verdict was refreshed too late, but the sender began")

    async def send_async():
        send()

    monkeypatch.setattr(llm_ollama, "_read_verdict", reread)
    target = {"provider": "openai-compatible", "base_url": "http://gateway.lan/v1", "resolved_model": "fixture",
              "ollama_checked": True}
    llm_ollama._set_verdict(target, ("original caution", "test"))
    dispatch = llm_ollama.limit_compatible_send(target, send_async if asynchronous else send)
    _usage_wait._note_presend_wait()
    with slots.model_call_scope("test", deadline_ts=43.0), pytest.raises(slots.ModelSlotTimeout) as expired:
        if asynchronous:
            asyncio.run(dispatch())
        else:
            dispatch()
    assert expired.value.slot_acquired and "route_caution" not in target
    assert not list(queue_root.glob("*/*.slot")) and not list(queue_root.glob("*/*.ticket"))


@pytest.mark.parametrize("phase, settled", [("stale-read", False), ("queued-read", False), ("stale-read", True)])
def test_a_stop_during_the_presend_read_releases_exactly_the_unsent_attempt(root, monkeypatch, phase, settled):
    """Stop meets a dispatched attempt whose own sender still reads its route, after an accounting wait or behind its
    slot: nothing is sent, that attempt alone is released and its claim comes back. A bill recorded for it meanwhile
    stays, and so does another attempt's row."""
    from ouroboros import _usage_wait, llm_ollama, model_concurrency
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted, physical_attempt_headroom
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.task_results import write_task_result

    write_task_result(root, "root", "running", root_task_id="root")
    monkeypatch.setattr(_usage_wait, "_PRESEND_WAIT_GENERATION", 0)
    monkeypatch.setattr(model_concurrency, "model_call_slot",
                        lambda *_a, **_k: nullcontext((phase == "queued-read", None)))
    request = ua.AttemptRequest(model="stub", provider="local", drive_root=root, reservation_usd=1.0)
    ua.mark_dispatched(ua.reserve_attempt(request))
    other_row, = attempt_rows_in_start_order(root)
    stop, held = [], []

    def read(*_):
        if settled:
            ua.settle_attempt(held[0], {}, cost_usd=0.25, cost_final=True)
        stop.append(True)
        return "fresh", "test"

    monkeypatch.setattr(llm_ollama, "_read_verdict", read)
    target = {"ollama_checked": True}
    llm_ollama._set_verdict(target, ("prepared", "test"))
    dispatch = llm_ollama.limit_compatible_send(target, lambda: pytest.fail("sent after Stop"))
    if phase == "stale-read":
        _usage_wait._note_presend_wait()
    with ua.physical_attempt_limit(1), task_model_wait_scope(
            task={"id": "root", "_attempt": 1}, drive_root=root, event_queue=None, worker_slot_held=False,
            owner_control=lambda: "cancelled" if stop else None):
        with pytest.raises(PhysicalDispatchInterrupted) as stopped:
            ua.execute_physical_attempt(request, dispatch, before_dispatch=held.append)
        assert stopped.value.control_reason == "cancelled"
        assert physical_attempt_headroom() == (0 if settled else 1)
    untouched, row = attempt_rows_in_start_order(root)
    assert untouched == other_row and row["attempt_id"] == held[0].attempt_id
    assert (row["state"], row.get("cost_usd")) == (("settled", 0.25) if settled else ("released", None))


@pytest.mark.parametrize("phase, prior_state", [
    ("stale-read", None), ("queued-read", None), ("sender", None),
    ("stale-read", "unresolved"), ("stale-read", "settled"),
])
def test_cancelled_compatible_presend_read_keeps_exact_attempt_custody(root, monkeypatch, phase, prior_state):
    from ouroboros import _usage_wait, llm_ollama, model_concurrency
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_attempt import physical_attempt_headroom

    monkeypatch.setattr(_usage_wait, "_PRESEND_WAIT_GENERATION", 0)
    request = ua.AttemptRequest(model="stub", provider="local", drive_root=root, reservation_usd=1.0)
    other = ua.reserve_attempt(request)
    ua.mark_dispatched(other)
    other_row, = attempt_rows_in_start_order(root)

    @asynccontextmanager
    async def slot(*args, **kwargs):
        yield phase == "queued-read", None

    monkeypatch.setattr(model_concurrency, "model_call_slot_async", slot)

    async def exercise():
        blocked, unblock = asyncio.Event(), threading.Event()
        loop, read_ended, sent, captures = asyncio.get_running_loop(), [], [], []

        def read(*_):
            loop.call_soon_threadsafe(blocked.set)
            assert unblock.wait(5), "test never released its preparatory reader"
            read_ended.append(True)
            return "fresh", "test"

        async def sender():
            sent.append(True)
            blocked.set()
            await asyncio.Future()

        monkeypatch.setattr(llm_ollama, "_read_verdict", read)
        target = {"ollama_checked": True}
        llm_ollama._set_verdict(target, ("prepared", "test"))
        dispatch = llm_ollama.limit_compatible_send(target, sender)
        if phase == "stale-read":
            _usage_wait._note_presend_wait()

        def bind(reservation):
            captures.append(reservation)

        direct = []

        async def consume():
            # Observe the receipt before crossing the Task boundary: CPython 3.10
            # can reconstruct CancelledError there without its message or fields.
            try:
                await ua.execute_physical_attempt_async(request, dispatch, before_dispatch=bind)
            except asyncio.CancelledError as exc:
                direct.append(exc)
                raise

        with ua.physical_attempt_limit(1):
            task = asyncio.create_task(consume())
            try:
                await asyncio.wait_for(blocked.wait(), timeout=5)
                before = attempt_rows_in_start_order(root)[-1]
                assert before["state"] == "dispatched"
                if prior_state == "unresolved":
                    ua.mark_unresolved(captures[0], "independent observation")
                elif prior_state == "settled":
                    ua.settle_attempt(captures[0], {}, cost_usd=0.25, cost_final=True)
                previous = attempt_rows_in_start_order(root)[-1]
                assert task.cancel("stop waiting")
                await asyncio.sleep(0)  # deliver cancellation while the read is still blocked
            finally:
                unblock.set()
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await asyncio.wait_for(task, timeout=5)
            assert task.cancelled()
            inner, = direct
            assert inner.args == ("stop waiting",)
            capture = inner.physical_attempt_capture
            expected = prior_state or ("unresolved" if phase == "sender" else "released")
            assert capture.state == expected
            outer = cancelled.value
            if sys.version_info >= (3, 11) or outer.args:
                assert outer.args == inner.args
            if sys.version_info >= (3, 11) or hasattr(outer, "physical_attempt_capture"):
                assert outer.physical_attempt_capture == capture
            assert physical_attempt_headroom() == (1 if expected == "released" else 0)
        untouched, row = attempt_rows_in_start_order(root)
        assert untouched == other_row
        assert row["attempt_id"] == capture.attempt_id == captures[0].attempt_id
        assert row["state"] == capture.state == expected
        assert row.get("cost_usd") == (0.25 if expected == "settled" else None)
        assert bool(row.get("cost_final")) == (expected == "settled")
        if prior_state:
            assert row == previous
        if expected == "released":
            assert row["reason"] == "before_dispatch_failed:PresendReadCancelled"
        assert sent == ([True] if phase == "sender" else [])
        assert read_ended == ([] if phase == "sender" else [True])

    asyncio.run(exercise())


def test_a_caution_counts_as_told_only_once_a_line_carried_it(install_http, world):
    """An emitter that reports a failed enqueue leaves the caution pending and its route untold; the line that
    carries it tells it once — the first-use warning is never marked shown before it reached the chat."""
    from ouroboros.llm_ollama_guard import TOLD
    from ouroboros.loop_transport import note_route_caution
    from ouroboros.loop_transport import emit_route_notice

    usage, failed = {}, []

    def broken(line):
        failed.append(line)
        return False

    note_route_caution(usage, "words of an unnamed route", route="route-digest")
    emit_route_notice(usage, broken)
    assert failed and usage.get("_route_cautions_pending"), "an enqueue nobody took keeps the words"
    assert TOLD not in _store(), "and its route stays untold"
    said = []
    emit_route_notice(usage, said.append)
    assert said == ["🌐 words of an unnamed route"] and not usage.get("_route_cautions_pending")
    assert len(_store()[TOLD]) == 1, "told once, by the line that carried it"
