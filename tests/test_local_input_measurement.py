"""The owned server counts with its actual formatter and never invokes inference."""
import asyncio
import copy
import os
from types import SimpleNamespace

import httpx
import pytest

from ouroboros.local_model_server import (
    input_fingerprint,
    install_served_formatter_call,
    measure_chat_input,
    with_measurement_route,
    with_template_arguments,
)


@pytest.fixture
def native_model(monkeypatch):
    """A model whose handler the owned server built: its patches installed first, as ``main`` does, and
    restored after the test."""
    llama = pytest.importorskip("llama_cpp")
    chat_format = llama.llama_chat_format
    monkeypatch.setattr(chat_format.Jinja2ChatFormatter, "__call__", chat_format.Jinja2ChatFormatter.__call__)
    monkeypatch.setattr(chat_format, "chat_formatter_to_chat_completion_handler",
                        chat_format.chat_formatter_to_chat_completion_handler)
    install_served_formatter_call()
    seen = []

    def formatter(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(prompt="actual rendered template", added_special=True)

    def tokenize(text, *, add_bos, special):
        assert text == b"actual rendered template" and not add_bos and special
        return list(range(60826))

    handler = llama.llama_chat_format.chat_formatter_to_chat_completion_handler(formatter)
    return SimpleNamespace(chat_handler=None, chat_format="actual-configured-format",
        _chat_handlers={"actual-configured-format": handler}, n_ctx=lambda: 81920, tokenize=tokenize,
        create_completion=lambda **kwargs: pytest.fail("Measurement must not generate"), seen=seen)


def test_selected_formatter_tokenizer_and_serving_capacity_are_used(native_model):
    payload = {"model": "local-model", "messages": [{"role": "user", "content": "exact"}],
               "tools": [{"type": "function", "function": {"name": "inspect"}}], "tool_choice": "auto"}
    result = measure_chat_input(native_model, payload)
    assert result["input_tokens"] == 60826 and result["context_window"] == 81920
    assert result["input_is_exact"] and result["output_limit_enforced"]
    assert result["native_input_sha256"] == input_fingerprint(payload)
    assert native_model.seen == [{**{key: None for key in ("functions", "function_call")},
                                 **{key: payload[key] for key in ("messages", "tools", "tool_choice")}}]
    assert "actual rendered template" not in str(result)


def test_the_count_renders_and_fingerprints_the_requests_template_switch(native_model):
    """The switch a ``none`` request carries reaches the counted render and its fingerprint, which then equals the
    host candidate's (the switch still in ``extra_body`` there) and differs from a request without it."""
    plain = {"model": "local-model", "messages": [{"role": "user", "content": "exact"}]}
    switch = {"enable_thinking": False}
    result = measure_chat_input(native_model, {**plain, "chat_template_kwargs": switch})
    assert native_model.seen[-1]["enable_thinking"] is False
    assert result["native_input_sha256"] == input_fingerprint({**plain, "extra_body": {"chat_template_kwargs": switch}})
    assert result["native_input_sha256"] != measure_chat_input(native_model, plain)["native_input_sha256"]
    assert "enable_thinking" not in native_model.seen[-1]


def test_measurement_fingerprint_is_after_host_metadata_scrubbing(native_model):
    payload = {"model": "local-model", "messages": [
        {"role": "user", "content": "exact", "_context_capsule": "host-only"},
    ], "tools": []}
    clean = {**payload, "messages": [{"role": "user", "content": "exact"}], "tools": []}
    result = measure_chat_input(native_model, clean)
    assert result["native_input_sha256"] == input_fingerprint(clean)
    assert result["native_input_sha256"] != input_fingerprint(payload)


def test_finalize_measures_the_provider_clean_candidate_not_the_caller_payload(monkeypatch):
    from ouroboros import llm_local

    client = object.__new__(llm_local._LocalLaneMixin)
    payload = {"model": "local-model", "messages": [
        {"role": "user", "content": "exact", "_context_capsule": "host-only"},
    ], "max_tokens": 256}
    clean = {"model": "local-model", "messages": [{"role": "user", "content": "exact"}], "max_tokens": 256}
    seen = []

    monkeypatch.setattr(llm_local, "_finalized_physical_candidate", lambda target, value, surface: clean)
    monkeypatch.setattr("ouroboros.local_model.get_manager", lambda: SimpleNamespace(
        measure_prepared_input=lambda value: seen.append(copy.deepcopy(value)) or {
            "supported": True, "input_is_exact": True, "input_tokens": 8,
            "context_window": 81920, "process_id": 1,
            "native_input_sha256": input_fingerprint(value),
            "output_limit_enforced": True,
            "reasoning_included_in_limit": True,
            "tokenizer_template_provenance": {"source": "fixture"},
        }))
    target = {"provider": "local", "resolved_model": "local-model", "usage_model": "local-model"}
    assert client._finalize_local_candidate(target, payload) == clean
    assert seen == [clean]
    assert target["local_input_measurement"]["native_input_sha256"] == input_fingerprint(clean)


def test_unrecognized_handler_is_not_called_to_guess_its_behavior(native_model):
    native_model.chat_handler = lambda **kwargs: pytest.fail("Opaque handler was invoked")
    result = measure_chat_input(native_model, {"messages": []})
    assert not result["supported"] and result["input_tokens"] is None
    assert not result["output_limit_enforced"] and native_model.seen == []


def test_count_waits_for_generation_without_using_its_interrupt_lock(native_model, monkeypatch):
    FastAPI = pytest.importorskip("fastapi").FastAPI
    server = pytest.importorskip("llama_cpp.server.app")

    async def run():
        inner, outer = asyncio.Lock(), asyncio.Lock()
        monkeypatch.setattr(server, "llama_inner_lock", inner)
        monkeypatch.setattr(server, "llama_outer_lock", outer)
        monkeypatch.setattr(server, "_llama_proxy", lambda _model: native_model)
        app = with_measurement_route(FastAPI())
        app.dependency_overrides[server.authenticate] = lambda: None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            await inner.acquire()
            request = asyncio.create_task(client.post("/extras/measure_chat", json={
                "model": "local-model", "messages": [{"role": "user", "content": "exact"}]}))
            await asyncio.sleep(0.02)
            assert not request.done() and not outer.locked() and not native_model.seen
            inner.release()
            result = await request
            assert result.status_code == 200
            assert result.json()["input_tokens"] == 60826 and result.json()["process_id"] == os.getpid()
            assert not inner.locked() and not outer.locked()

    asyncio.run(run())


def test_the_count_route_fingerprints_the_switch_the_host_sent(native_model, monkeypatch):
    """The route itself (Opus A2, PR-S3 r1): the vendor request model drops ``chat_template_kwargs``, so the carrier's
    binding is what reaches both the counted render and the fingerprint the host compares with its candidate."""
    FastAPI = pytest.importorskip("fastapi").FastAPI
    server = pytest.importorskip("llama_cpp.server.app")
    candidate = {"model": "local-model", "messages": [{"role": "user", "content": "exact"}],
                 "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}

    async def run():
        monkeypatch.setattr(server, "_llama_proxy", lambda _model: native_model)
        app = with_template_arguments(with_measurement_route(FastAPI()))
        app.dependency_overrides[server.authenticate] = lambda: None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            return (await client.post("/extras/measure_chat", json=candidate)).json()

    result = asyncio.run(run())
    assert native_model.seen[-1]["enable_thinking"] is False
    assert result["native_input_sha256"] == input_fingerprint(candidate)


@pytest.mark.parametrize("aliases,default,current,mode,expected", [
    (("managed",), "managed", "managed", "decoder", "ready"),
    (("configured", "other"), "configured", "configured", "decoder", "ready"),
    (("configured", "local-model"), "configured", "local-model", "decoder", "ready"),
    (("configured", "local-model"), "configured", "configured", "decoder", "selected_model_not_loaded"),
    (("configured", "other"), "configured", "other", "decoder", "selected_model_not_loaded"),
    (("configured",), "configured", "configured", "embedding", "embedding_or_pooling_mode"),
    (("configured",), "configured", "configured", "pooled", "embedding_or_pooling_mode"),
    (("configured",), "configured", "configured", "encoder", "no_decoder"),
    (("configured",), "configured", "configured", "vocab-only", "no_weights"),
    (("configured",), "configured", "configured", "unknown", "unavailable"),
])
def test_loaded_chat_status_observes_the_wires_current_selection(monkeypatch, aliases, default, current, mode, expected):
    """The known version is the one a first install takes (``VERIFIED_RUNTIME_VERSION``): a pin raised without this
    check learning the new layout answers ``unavailable`` here for every loaded model."""
    import sys
    from types import SimpleNamespace

    from ouroboros.local_model_launch import VERIFIED_RUNTIME_VERSION
    from ouroboros.local_model_server import loaded_chat_status

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        __version__="0.3.37" if mode == "unknown" else VERIFIED_RUNTIME_VERSION, LLAMA_POOLING_TYPE_NONE=0,
        llama_model_has_decoder=lambda _: mode != "encoder",
        llama_pooling_type=lambda _: int(mode == "pooled"),
        llama_chat_format=SimpleNamespace(),
    ))

    class Proxy:
        _default_model_alias = default
        _current_model_alias = current
        _current_model = SimpleNamespace(
            model_params=SimpleNamespace(vocab_only=mode == "vocab-only"),
            context_params=SimpleNamespace(embeddings=mode == "embedding"),
            _model=SimpleNamespace(model=object()), _ctx=SimpleNamespace(ctx=object()),
            chat_handler=lambda **_: pytest.fail("readiness must not invoke the chat handler"),
        )

        def __iter__(self):
            return iter(aliases)

        def __call__(self, *args):
            pytest.fail("selecting through the vendor proxy can load a model")

    assert loaded_chat_status(Proxy()) == expected


def test_owned_chat_readiness_get_uses_vendor_auth_and_inner_lock(monkeypatch):
    import anyio

    fastapi = pytest.importorskip("fastapi")
    llama = pytest.importorskip("llama_cpp")
    server = pytest.importorskip("llama_cpp.server.app")
    from ouroboros.local_model_server import LOCAL_WIRE_API_KEY, LOCAL_WIRE_MODEL, MEASURE_CHAT_PATH

    if llama.__version__ not in ("0.3.19", "0.3.38"):
        pytest.skip("The positive receiver case requires an audited llama-cpp-python runtime")

    def must_not_run(*args, **kwargs):
        pytest.fail("GET must not call the proxy, load the model or invoke the handler")

    native, context = object(), object()
    proxy = object.__new__(server.LlamaProxy)
    proxy._model_settings_dict = {"configured-default": None, LOCAL_WIRE_MODEL: None}
    proxy._default_model_alias = "configured-default"
    proxy._current_model_alias = LOCAL_WIRE_MODEL
    proxy._current_model = SimpleNamespace(
        model_params=SimpleNamespace(vocab_only=False), context_params=SimpleNamespace(embeddings=False),
        _model=SimpleNamespace(model=native), _ctx=SimpleNamespace(ctx=context), chat_handler=must_not_run,
    )
    monkeypatch.setattr(server.LlamaProxy, "__call__", must_not_run)
    monkeypatch.setattr(server.LlamaProxy, "load_llama_from_model_settings", must_not_run)
    monkeypatch.setattr(server, "_llama_proxy", proxy)
    monkeypatch.setattr(server, "_server_settings", SimpleNamespace(api_key="local"))
    observed = []

    async def run():
        inner, outer = anyio.Lock(), anyio.Lock()
        monkeypatch.setattr(server, "llama_inner_lock", inner)
        monkeypatch.setattr(server, "llama_outer_lock", outer)

        def has_decoder(ptr):
            assert ptr is native and inner.locked()
            observed.append("decoder")
            return True

        def pooling_type(ptr):
            assert ptr is context and inner.locked()
            observed.append("pooling")
            return llama.LLAMA_POOLING_TYPE_NONE

        monkeypatch.setattr(llama, "llama_model_has_decoder", has_decoder)
        monkeypatch.setattr(llama, "llama_pooling_type", pooling_type)
        identity = "a" * 64
        app = with_template_arguments(with_measurement_route(fastapi.FastAPI(), calibration=identity))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            async def get(headers=None):
                response = await asyncio.wait_for(client.get(MEASURE_CHAT_PATH, headers=headers), timeout=3)
                assert not response.request.content
                return response

            headers = {"Authorization": f"Bearer {LOCAL_WIRE_API_KEY}"}
            for refused in (None, {"Authorization": "Bearer wrong-test-value"}):
                assert (await get(refused)).status_code == 401
            assert not observed
            async with outer:  # A waiting chat must not block this read of the inner lock.
                ready = await get(headers)
                assert ready.status_code == 200
                assert ready.json() == {"process_id": os.getpid(), "model": LOCAL_WIRE_MODEL, "chat_readiness": "ready",
                                       "calibration_identity": identity}
                assert not inner.locked() and outer.locked()
                assert observed == ["decoder", "pooling"]
            async with inner:
                busy = await get(headers)
                assert busy.status_code == 200
                assert busy.json() == {**ready.json(), "chat_readiness": "unavailable",
                                       "calibration_identity": identity}
                assert inner.locked() and not outer.locked()
                assert observed == ["decoder", "pooling"]
        assert proxy._current_model_alias == LOCAL_WIRE_MODEL

    asyncio.run(run())


def test_settings_counts_only_the_ready_selection_without_waiting_or_loading(native_model, monkeypatch):
    import anyio

    llama = pytest.importorskip("llama_cpp")
    server = pytest.importorskip("llama_cpp.server.app")
    FastAPI = pytest.importorskip("fastapi").FastAPI
    from ouroboros.local_model_server import MEASURE_LOADED_CHAT_PATH, LOCAL_WIRE_MODEL
    from ouroboros.nano_budget_reference import MIXED

    def must_not_run(*args, **kwargs):
        pytest.fail("Settings acquired the interrupt lock or selected a model through the loader")

    proxy = object.__new__(server.LlamaProxy)
    proxy._model_settings_dict = {LOCAL_WIRE_MODEL: None, "other": None}
    proxy._default_model_alias = "other"
    proxy._current_model_alias = LOCAL_WIRE_MODEL
    proxy._current_model = native_model
    native_model.model_params = SimpleNamespace(vocab_only=False)
    native_model.context_params = SimpleNamespace(embeddings=False)
    native_model._model = SimpleNamespace(model=object())
    native_model._ctx = SimpleNamespace(ctx=object())
    tokenize = native_model.tokenize
    native_model.tokenize = lambda text, **kw: [1] * 35 if text == MIXED.encode() else tokenize(text, **kw)
    monkeypatch.setattr(server.LlamaProxy, "__call__", must_not_run)
    monkeypatch.setattr(server, "_llama_proxy", proxy)
    monkeypatch.setattr(llama, "llama_model_has_decoder", lambda _: True)
    monkeypatch.setattr(llama, "llama_pooling_type", lambda _: llama.LLAMA_POOLING_TYPE_NONE)

    async def run():
        inner = anyio.Lock()
        monkeypatch.setattr(server, "llama_inner_lock", inner)
        monkeypatch.setattr(server, "llama_outer_lock", SimpleNamespace(acquire=must_not_run))
        app = with_template_arguments(with_measurement_route(FastAPI()))
        app.dependency_overrides[server.authenticate] = lambda: None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            payload = {"model": LOCAL_WIRE_MODEL, "messages": [{"role": "user", "content": "synthetic"}],
                       "chat_template_kwargs": {"enable_thinking": True}}

            async def count(**override):
                response = await asyncio.wait_for(client.post(MEASURE_LOADED_CHAT_PATH, json={**payload, **override}), 1)
                assert response.status_code == 200
                row = response.json()
                assert row["loaded_only"] and row["process_id"] == os.getpid()
                return row

            async with inner:
                assert (await count())["reason"] == "count_busy"
                assert inner.locked()
            assert (await count(model="other"))["reason"] == "selected_model_not_loaded"
            proxy._current_model_alias = "other"
            assert (await count())["reason"] == "selected_model_not_loaded"
            proxy._current_model_alias = LOCAL_WIRE_MODEL
            proxy._current_model = None
            assert (await count())["reason"] == "selected_model_not_loaded"
            proxy._current_model = native_model
            native_model.model_params.vocab_only = True
            assert (await count())["reason"] == "no_weights"
            native_model.model_params.vocab_only = False
            with monkeypatch.context() as patch:
                patch.setattr(llama, "__version__", "unproved")
                assert (await count())["reason"] == "selected_formatter_unverified"
            native_model.chat_handler = must_not_run  # callable but not the audited single-completion formatter
            assert (await count())["reason"] == "selected_formatter_not_measurable"
            native_model.chat_handler = None
            assert not native_model.seen
            counted = await count()
            assert (counted["input_tokens"], counted["reference_text_tokens"]) == (60826, 35)
            assert counted["native_input_sha256"] == input_fingerprint(payload)
            assert native_model.seen[0]["enable_thinking"] is True and not inner.locked()

    asyncio.run(run())


def test_the_optional_text_count_never_waits_behind_a_generation(monkeypatch):
    """The planning count of fragments is optional: a generation holding the inference lock gets ``text_count_busy``
    at once, with no model selected and nothing tokenized, and the lock is left exactly as it was."""
    import anyio

    FastAPI = pytest.importorskip("fastapi").FastAPI
    server = pytest.importorskip("llama_cpp.server.app")
    from ouroboros.local_model_server import (
        COUNT_TEXT_BUSY, COUNT_TEXT_PATH, LOCAL_WIRE_MODEL, text_fingerprint,
    )

    seen = []
    model = SimpleNamespace(n_ctx=lambda: 81920,
                            tokenize=lambda text, *, add_bos, special: seen.append(text) or list(range(len(text))))

    def proxy(alias):
        seen.append(alias)
        return model

    identity = "b" * 64

    async def run():
        inner, outer = anyio.Lock(), anyio.Lock()
        monkeypatch.setattr(server, "llama_inner_lock", inner)
        monkeypatch.setattr(server, "llama_outer_lock", outer)
        monkeypatch.setattr(server, "_llama_proxy", proxy)
        app = with_measurement_route(FastAPI(), calibration=identity)
        app.dependency_overrides[server.authenticate] = lambda: None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            async with inner:  # a generation holds the engine
                busy = await asyncio.wait_for(client.post(COUNT_TEXT_PATH, json={"texts": ["one", "two"]}), timeout=3)
                assert busy.status_code == 200
                assert busy.json() == {"supported": False, "input_is_exact": False, "counts": None,
                                       "context_window": None, "process_id": os.getpid(),
                                       "native_input_sha256": text_fingerprint(["one", "two"]),
                                       "reason": COUNT_TEXT_BUSY, "calibration_identity": identity}
                assert seen == [] and inner.locked() and not outer.locked()
            counted = (await client.post(COUNT_TEXT_PATH, json={"texts": ["one", "two"]})).json()
            assert counted == {"supported": True, "input_is_exact": True, "counts": [3, 3], "context_window": 81920,
                               "process_id": os.getpid(), "native_input_sha256": text_fingerprint(["one", "two"]),
                               "reason": None, "calibration_identity": identity}
            assert seen == [LOCAL_WIRE_MODEL, b"one", b"two"] and not inner.locked() and not outer.locked()
            seen.clear()
            refused = (await client.post(COUNT_TEXT_PATH, json={"texts": [str(n) for n in range(33)]})).json()
            assert (refused["supported"], refused["counts"], refused["reason"]) == (False, None, "text_count_refused")
            assert seen == [LOCAL_WIRE_MODEL]  # the server's own limits stay: nothing of an oversized call is counted

    asyncio.run(run())


def test_the_owned_app_takes_the_served_vocabulary_identity_from_the_vendor_call_shape(monkeypatch, tmp_path):
    """``owned_app`` reads the vendor's own ``model_settings`` keyword and the exact ``Jinja2ChatFormatter`` the
    server serves: one ordinary native GGUF setting gives the loaded vocabulary its identity. An empty
    ``CONFIG_FILE`` is the launch helpers' "no config file" (``with_last_position_logits``), so the wrapper treats
    it as none; on llama-cpp-python 0.3.38 the vendor's own ``create_app`` refuses an empty one before this
    wrapper's answer is ever used, which is why the vendor call itself is stood in for here."""
    llama = pytest.importorskip("llama_cpp")
    server = pytest.importorskip("llama_cpp.server.app")
    FastAPI = pytest.importorskip("fastapi").FastAPI
    from ouroboros import local_model_server as owned

    if llama.__version__ not in ("0.3.19", "0.3.38"):
        pytest.skip("The positive receiver case requires an audited llama-cpp-python runtime")

    path = tmp_path / "fixture.gguf"
    path.write_bytes(b"gguf")
    settings = SimpleNamespace(model=str(path))
    formatter = llama.llama_chat_format.Jinja2ChatFormatter(template="{{ messages }}", eos_token="</s>",
                                                            bos_token="<s>")
    model = SimpleNamespace(model_path=str(path), chat_format="chat_template.default")
    monkeypatch.setattr(owned, "served_chat_formatter", lambda _model: formatter)
    seen = []

    def create_app(*args, **kwargs):
        seen.append((args, kwargs))
        monkeypatch.setattr(server, "_llama_proxy", SimpleNamespace(_current_model=model))
        return FastAPI()

    expected = owned.calibration_identity(owned.calibration_artifact(settings), model)
    assert len(expected) == 64

    def readiness(app):
        app.dependency_overrides[server.authenticate] = lambda: None

        async def get():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
                return (await client.get(owned.MEASURE_CHAT_PATH)).json()

        return asyncio.run(get())["calibration_identity"]

    owned_app = owned.owned_create_app(create_app)
    monkeypatch.delenv("CONFIG_FILE", raising=False)
    assert readiness(owned_app(model_settings=[settings])) == expected
    assert seen == [((), {"model_settings": [settings]})]
    monkeypatch.setenv("CONFIG_FILE", "")
    assert readiness(owned_app(model_settings=[settings])) == expected
    monkeypatch.setenv("CONFIG_FILE", "/etc/llama.json")
    assert readiness(owned_app(model_settings=[settings])) == ""  # a config file owns every model setting
    monkeypatch.delenv("CONFIG_FILE")
    assert readiness(owned_app()) == "" and readiness(owned_app(model_settings=[settings, settings])) == ""
