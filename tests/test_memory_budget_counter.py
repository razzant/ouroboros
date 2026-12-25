"""Private bytes follow a successful proof only, on the exact selected local HTTP connection."""
import json
import socket
import threading
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from ouroboros import memory_budget, memory_budget_counter as counter
from ouroboros.nano_budget_reference import probe


@contextmanager
def server(tmp_path, mode, host, tls=None, functions=None, idle=None):
    path = tmp_path / "fixture.gguf"
    path.write_bytes(b"a different vocabulary could live here; use only the server's tokenizer")
    initial = dict(model_alias="example", model_path=str(path), build_info="fixture", chat_template="fixed",
                   is_sleeping=mode == "sleeping", default_generation_settings={"n_ctx": 80_000},
                   chat_template_caps=dict(supports_tools=True, supports_tool_calls=True, supports_object_arguments=True))
    events = []
    render, count = functions or (lambda body: body["messages"][-1]["content"], len)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 0.25 if idle is not None else None

        def finish(self):
            super().finish()
            if idle is not None:
                idle.set()

        def handle_request(self):
            path = self.path.partition("?")[0]
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))) if self.command == "POST" else None
            events.append((path, body, self.headers["Host"], self.headers["Authorization"], self.client_address))
            status = 200
            if path == "/fixture/props":
                result = initial
                if mode == "changed" and len(events) > 5:
                    result = {**result, "chat_template": "other"}
                if mode == "gone_to_sleep" and len(events) > 5:
                    result = {**result, "is_sleeping": True}
                if mode == "changed_window" and len(events) > 5:
                    result = {**result, "default_generation_settings": {"n_ctx": 60_000}}
                if mode == "missing_window" and len(events) > 5:
                    result = {**result, "default_generation_settings": {}}
                if mode == "wrong_alias":
                    result = {**result, "model_alias": "other"}
                if mode == "redirect":
                    status = 302
            elif path == "/fixture/slots" and self.path.endswith("?fail_on_no_slot=1"):
                result = []
                if (mode == "busy" or (mode == "became_busy" and len(events) > 5)
                        or (mode == "busy_before_private" and len(events) > 10)):
                    status = 503
            elif path == "/fixture/apply-template" and self.path.endswith("?autoload=false"):
                if mode == "lost_reply" and len(events) > 10:
                    self.close_connection = True
                    return  # A private input reached the receiver; no retry is safe.
                prompt = render(body)
                result = {"prompt": prompt[::-1] if mode == "changed_render" and len(events) == 8 else prompt}
            elif path == "/fixture/tokenize" and self.path.endswith("?autoload=false"):
                size = count(body["content"]) + ((mode, len(events)) in {("changed_lexical", 9), ("changed_count", 10)})
                result = {"tokens": list(range(size))}
                if mode == "disconnected" and len(events) == 10:
                    self.close_connection = True
                if mode == "bad_tokenizer" and len(events) > 10:
                    result = {"tokens": [True]}
            else:
                status, result = 404, {}
            data = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            if status == 302:
                self.send_header("Location", "/not-selected")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = handle_request

        def log_message(self, *_):
            pass

    class LocalServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if host == "::1" else socket.AF_INET

        def handle_error(self, *_):
            import sys

            if tls is None and not isinstance(sys.exc_info()[1], ConnectionResetError):
                raise

    try:
        http = LocalServer((host, 0), Handler)
    except OSError:
        if host != "::1":
            raise
        pytest.skip("IPv6 loopback unavailable here")
    if tls is not None:
        http.socket = tls.wrap_socket(http.socket, server_side=True)
    thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.025}, daemon=True)
    thread.start()
    try:
        yield http.server_port, events
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("mode,reason", [
    ("stable", None), ("ipv6", None), ("sleeping", "selected_model_not_loaded"), ("busy", "count_busy"),
    ("became_busy", "count_busy"), ("redirect", "counter_unavailable"), ("wrong_alias", "unknown_window"),
    ("changed", "route_changed"), ("changed_window", "route_changed"), ("missing_window", "counter_unavailable"),
    ("changed_destination", "route_changed"), ("gone_to_sleep", "selected_model_not_loaded"),
    ("changed_render", "route_changed"), ("changed_lexical", "route_changed"), ("changed_count", "route_changed"),
    ("busy_before_private", "count_busy"), ("disconnected", "counter_unavailable"),
    ("lost_reply", "counter_unavailable"), ("bad_tokenizer", "counter_unavailable"), ("idle", None),
])
def test_standalone_reproves_its_batch_receiver_and_never_uses_the_host_file(tmp_path, monkeypatch, mode, reason):
    from ouroboros import llm_routing

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("NO_PROXY", raising=False)
    idle = threading.Event() if mode == "idle" else None
    with server(tmp_path, mode, "::1" if mode == "ipv6" else "127.0.0.1", idle=idle) as (port, events):
        monkeypatch.setattr(llm_routing, "resolve_target", lambda *_, **__: dict(
            provider="openai-compatible", base_url=f"http://localhost:{port}/fixture/v1", resolved_model="example",
            api_key="synthetic", default_headers={"X-Configured": "fixture"}))
        original_open = open

        def no_weights(path, *args, **kwargs):
            assert not str(path).endswith(".gguf"), "a path in /props is not the serving artifact"
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr("builtins.open", no_weights)
        timers = []

        def track_timer(*args):
            timers.append(timer := threading.Timer(*args))
            return timer

        monkeypatch.setattr(counter, "Timer", track_timer)
        if mode == "changed_destination":
            connect = counter._connect

            def shifted_destination(*args):
                connection, destination = connect(*args)
                return connection, (destination, "changed") if events else destination

            monkeypatch.setattr(counter, "_connect", shifted_destination)

        def batch():
            with counter.standalone_counter({}, "openai-compatible::example") as (meter, binding):
                assert binding["context_window"] == 80_000
                public_payload = probe("example", True)
                public = meter.probe(public_payload)
                assert public["input_tokens"] == public["reference_text_tokens"] == len(counter.MIXED)
                assert len(events) == 5 and len(timers) == 1 and timers[0].finished.is_set()
                if idle is not None:
                    assert idle.wait(3), "preflight connection was not retired"
                    monkeypatch.setattr(counter, "monotonic", lambda old=counter.monotonic: old() + 13)
                private = {"model": "example", "messages": [{"role": "user", "content": "Only local memory"}]}
                rows = meter.measure(public_payload, public, [private, private])
                assert [row["input_tokens"] for row in rows] == [len("Only local memory")] * 2

        if reason is None:
            batch()
        else:
            with pytest.raises(counter.CounterUnavailable, match=f"^{reason}$"):
                batch()
        assert {e[2] for e in events} == {f"localhost:{port}"}
        assert {e[3] for e in events} == {"Bearer synthetic"}
        before, after = events[:5], events[5:]
        assert len({e[4] for e in before}) == 1
        assert len({e[4] for e in after}) <= 1 and all(e[4] != before[0][4] for e in after)
        assert all(not e[1] or e[1].get("model") == "example" for e in events)
        for connection in (before, after):
            tokenizes = [e[1] for e in connection if e[0].endswith("/tokenize")]
            assert all(row["add_special"] is row["parse_special"] is (i > 0) for i, row in enumerate(tokenizes))
        private_renders = [e for e in events if e[0].endswith("/apply-template") and "Only local memory" in str(e[1])]
        if reason is None or mode in {"lost_reply", "bad_tokenizer"}:
            assert [e[:2] for e in after[:5]] == [e[:2] for e in before]
            assert len(private_renders) == (1 if reason else 2)
            if reason:
                assert events[-1][0].endswith("/apply-template" if mode == "lost_reply" else "/tokenize")
        else:
            assert all("Only local memory" not in str(e[1]) for e in events)
        if mode in {"sleeping", "busy", "redirect", "wrong_alias"}:
            assert not after and len(timers) == 1 and all(e[1] is None for e in events)
        else:
            assert len(timers) == 2 and all(timer.finished.is_set() for timer in timers)
        if mode in {"changed_window", "missing_window"}:
            assert [(e[0], e[1]) for e in after] == [("/fixture/props", None)]
        if mode == "disconnected":
            assert len(after) == 5  # The closed proof socket was never replaced.


def test_standalone_busy_preflight_refuses_before_capture(tmp_path, monkeypatch):
    from ouroboros import llm_routing

    model = "openai-compatible::example"
    with server(tmp_path, "busy", "127.0.0.1") as (port, events):
        monkeypatch.setattr(llm_routing, "resolve_target", lambda *_, **__: dict(
            provider="openai-compatible", base_url=f"http://127.0.0.1:{port}/fixture/v1", resolved_model="example"))
        with counter.standalone_counter({}, model) as (meter, binding):
            with pytest.raises(counter.CounterUnavailable, match="^count_busy$"):
                memory_budget._measure_variants(meter, lambda: pytest.fail("busy preflight captured memory"),
                                                binding, 80_000)
        assert [event[0] for event in events] == ["/fixture/props", "/fixture/slots"]


def test_standalone_tls_uses_app_trust_without_replacing_the_hostname(tmp_path, monkeypatch):
    import ssl

    from ouroboros import config, llm_routing
    from tests._throwaway_ca import throwaway_ca

    ca, leaf, key = throwaway_ca(tmp_path)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(leaf, key)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_EXTRA_CA_BUNDLE", raising=False)
    with server(tmp_path, "stable", "127.0.0.1", tls) as (port, events):
        for host, trust, should_connect in [("127.0.0.1", False, False), ("localhost", True, False), ("127.0.0.1", True, True)]:
            if trust:
                monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(ca))
            monkeypatch.setattr(llm_routing, "resolve_target", lambda *_, **__: dict(
                provider="openai-compatible", base_url=f"https://{host}:{port}/fixture/v1", resolved_model="example",
                api_key="synthetic"))
            if should_connect:
                with counter.standalone_counter({}, "openai-compatible::example") as (meter, _):
                    assert meter.probe(probe("example", True))["input_is_exact"]
            else:
                with pytest.raises(counter.CounterUnavailable, match="^counter_unavailable$"):
                    with counter.standalone_counter({}, "openai-compatible::example"):
                        pytest.fail("unverified TLS was accepted")
                assert not events  # handshake refused before HTTP and credentials


@contextmanager
def _owned_receiver(port, pid, *, close_after_probe=False, idle=None, mode="same_peer"):
    from ouroboros.local_model_server import MEASURE_LOADED_CHAT_PATH, input_fingerprint
    from ouroboros.nano_budget_reference import LEXICAL_COUNT, _CHAT

    events = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 0.25 if idle is not None else None

        def finish(self):
            super().finish()
            if idle is not None:
                idle.set()

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            events.append((self.client_address, self.path, self.headers["Authorization"], payload))
            exact = payload["messages"][0]["content"] == "Keep the owner’s words."
            if not exact and mode == "lost_reply":
                self.close_connection = True
                return  # The private request arrived; its outcome must not cause a repeat.
            second = len(events) > 1
            if exact:
                count, digest = next(iter(_CHAT[payload["chat_template_kwargs"]["enable_thinking"]]))
                count += second and mode == "changed_proof"
            else:
                count, digest = len(json.dumps(payload, ensure_ascii=False)), "fixture"
            window = 60_000 if second and mode == "changed_window" else 80_000
            busy = second and mode == "became_busy"
            key = {"missing_key": "" if second else "a" * 64, "changed_key": ("b" if second else "a") * 64}.get(mode, "")
            facts = dict(process_id=pid, context_window=window, loaded_only=True, input_is_exact=not busy,
                calibration_identity=key, reason="count_busy" if busy else "",
                input_tokens=count, native_input_sha256=input_fingerprint(payload), reference_text_tokens=LEXICAL_COUNT,
                tokenizer_template_provenance=dict(source="serving_llama_formatter", library_version="fixture",
                                                    formatter="fixture", rendered_prompt_sha256=digest))
            if exact and second:
                missing = {"missing_window": "context_window", "missing_fingerprint": "native_input_sha256",
                           "missing_lexical": "reference_text_tokens"}.get(mode)
                if missing:
                    del facts[missing]
                if mode == "missing_rendered":
                    del facts["tokenizer_template_provenance"]["rendered_prompt_sha256"]
                if mode == "changed_fingerprint":
                    facts["native_input_sha256"] = "a" * 64
            data = json.dumps(facts).encode()
            self.send_response(200 if self.path == MEASURE_LOADED_CHAT_PATH else 404)
            self.send_header("Content-Length", str(len(data)))
            if exact and close_after_probe:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield http.server_port, events
        finally:
            http.shutdown()
            thread.join(timeout=2)


@pytest.mark.parametrize("case,reason", [("same_peer", None), ("closed", "counter_unavailable"),
    ("replaced_at_same_port", "route_changed"), ("selection_changed", "route_changed"),
    ("changed_proof", "route_changed"), ("changed_window", "route_changed"), ("became_busy", "count_busy"),
    ("missing_window", "counter_unavailable"), ("missing_fingerprint", "counter_unavailable"),
    ("missing_lexical", "counter_unavailable"), ("missing_rendered", "counter_unavailable"),
    ("changed_fingerprint", "route_changed"), ("missing_key", "counter_unavailable"), ("changed_key", "route_changed"),
    ("binding_lost_before_count", "counter_unavailable"), ("binding_lost_after_count", "counter_unavailable"),
    ("artifact_lost", "counter_unavailable"), ("artifact_changed", "route_changed"),
    ("old_deadline_expired", None), ("lost_reply", "counter_unavailable"), ("pending", "pending_counter_unavailable")])
def test_built_in_meter_uses_the_probed_socket_and_sends_no_draft(tmp_path, monkeypatch, case, reason):
    from ouroboros import local_model
    from ouroboros.local_model_server import MEASURE_LOADED_CHAT_PATH

    marker = "private synthetic standing memory"
    with ExitStack() as original, ExitStack() as replacement:
        port, events = original.enter_context(_owned_receiver(0, 302,
            close_after_probe=case in {"closed", "replaced_at_same_port"}, mode=case))
        current = dict(confirmed=True, context_window=80_000, process_id=302, port=port)

        def serving_evidence(**_):
            return {} if case == "binding_lost_after_count" and len(events) >= 3 else current.copy()

        def serving_artifact():
            if case in {"artifact_lost", "artifact_changed"} and len(events) < 5:
                return {"model_path": "/synthetic/original.gguf", "port": port}
            if case == "artifact_changed":
                return {"model_path": "/synthetic/replacement.gguf", "port": port}
            return {}

        monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(
            serving_context_evidence=serving_evidence, serving_artifact=serving_artifact))
        monkeypatch.setattr(local_model, "local_dispatch_port", lambda: port)
        monkeypatch.setattr(memory_budget, "_round_frame", lambda *_: ([], {"role": "user", "content": "Synthetic facts."}))
        registry = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}))
        replacement_events = []

        def capture(*_):
            assert case != "pending", "draft capture must not open without verified local vocabulary"
            if case == "replaced_at_same_port":
                original.close()
                _, new_events = replacement.enter_context(_owned_receiver(port, 987))
                replacement_events.append(new_events)  # retain listener observations even if discovery has not updated
            if case == "selection_changed":
                current["process_id"] = 987
            if case == "binding_lost_before_count":
                current.clear()
            if case == "old_deadline_expired":
                monkeypatch.setattr(counter, "monotonic", lambda old=counter.monotonic: old() + 13)
            rows = [([{"role": "user", "content": text}], ()) for text in ("Frame", "Frame and extras", marker)]
            return rows, {"registry": registry}

        monkeypatch.setattr(memory_budget, "_capture", capture)
        monkeypatch.setattr(memory_budget, "_variants", lambda rows, *_, window_tokens: iter(rows))
        result = memory_budget.measure_main_memory_budget({"USE_LOCAL_MAIN": True, "OUROBOROS_EFFORT_TASK": "none"},
            tmp_path, **({"pending_edits": {"identity": "draft synthetic marker"}} if case == "pending" else {}))
        assert {event[1] for event in events} == {MEASURE_LOADED_CHAT_PATH}
        assert {event[2] for event in events} == {"Bearer local"}
        assert all(event[3] == events[0][3] for seen in replacement_events for event in seen)
        if case == "replaced_at_same_port":
            assert len(replacement_events[0]) == 1  # It saw only the fresh, public probe; the PID did not match.
        if reason:
            assert (result["status"], result["reason"]) == ("unavailable", reason), result
            assert not {"used_tokens", "available_tokens", "pending"} & result.keys()
            if case not in {"artifact_lost", "artifact_changed"}:
                assert marker not in str(events)
            if case in {"artifact_lost", "artifact_changed"}:
                assert len(events) == 5 and len({event[0] for event in events[1:]}) == 1 and marker in str(events[-1])
            elif case in {"lost_reply", "binding_lost_after_count"}:
                assert [e[3]["messages"][0]["content"] for e in events[2:]] == ["Frame"]
                assert events[2][0] == events[1][0]
            else:
                assert len(events) == (1 if case in {"selection_changed", "replaced_at_same_port", "pending",
                                                    "binding_lost_before_count"} else 2)
                assert all(e[3] == events[0][3] for e in events)
        else:
            assert result["status"] == "measured" and result["reference"] == "qwen35"
            assert len(events) == 5 and len({event[0] for event in events[1:]}) == 1 and marker in str(events[-1])
        assert events[0][3]["chat_template_kwargs"] == {"enable_thinking": False}


def test_built_in_fallback_counts_after_real_keep_alive_expiration(tmp_path, monkeypatch):
    from ouroboros import local_model

    idle = threading.Event()
    with _owned_receiver(0, 302, idle=idle) as (port, events):
        binding = dict(confirmed=True, context_window=80_000, process_id=302, port=port)
        monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(
            serving_context_evidence=lambda **_: binding, serving_artifact=dict))
        monkeypatch.setattr(local_model, "local_dispatch_port", lambda: port)
        monkeypatch.setattr(memory_budget, "_round_frame", lambda *_: ([], {"role": "user", "content": "Facts."}))
        registry = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}))

        def capture(*_):
            assert idle.wait(3), "first HTTP connection did not retire during capture"
            return [([{"role": "user", "content": text}], ()) for text in
                    ("Frame", "Frame plus extras", "Frame plus extras plus synthetic private memory")], {"registry": registry}

        monkeypatch.setattr(memory_budget, "_capture", capture)
        monkeypatch.setattr(memory_budget, "_variants", lambda rows, *_, window_tokens: iter(rows))
        result = memory_budget.measure_main_memory_budget({"USE_LOCAL_MAIN": True, "OUROBOROS_EFFORT_TASK": "none"},
                                                         tmp_path)
        assert result["status"] == "measured", result
        assert result["reference"] == "qwen35"
        assert len(events) == 5
        assert events[0][3] == events[1][3] and events[0][0] != events[1][0]
        assert len({row[0] for row in events[1:]}) == 1
        assert "synthetic private memory" in str(events[-1][3])


def test_busy_knowledge_lock_makes_snapshot_unavailable(tmp_path, monkeypatch):
    from ouroboros import context, knowledge, platform_layer
    from ouroboros.memory import Memory

    memory = Memory(tmp_path)
    memory.identity_path().parent.mkdir()
    memory.identity_path().write_text("Synthetic identity", encoding="utf-8")
    memory.scratchpad_path().write_text("Synthetic scratchpad", encoding="utf-8")
    address = knowledge.resolve_knowledge_address(tmp_path, knowledge.OVERVIEW_TOPIC, "global")
    address.shelf.mkdir(parents=True, exist_ok=True)
    lock = address.shelf / f"{knowledge.INDEX_FILE}.lock"
    monkeypatch.setattr(context, "_capture_context_core", lambda *_a, **_kw: pytest.fail("captured without a readable revision"))
    with lock.open("w+b") as writer:
        before = memory_budget._memory_revision(tmp_path, memory)
        platform_layer.file_lock_exclusive(writer.fileno())
        try:
            with pytest.raises(memory_budget.MeasurementUnavailable, match="^memory_snapshot_unavailable$"):
                memory_budget._capture(tmp_path, {})
        finally:
            platform_layer.file_unlock(writer.fileno())
        assert memory_budget._memory_revision(tmp_path, memory) == before


@pytest.mark.parametrize("case,reason", [
    ("same", None), ("empty", "counter_unavailable"), ("http-unavailable", "counter_unavailable"),
    ("different-key", "route_changed"), ("different-peer", "route_changed"),
    ("unknown-binding", "counter_unavailable"), ("different-binding", "route_changed"),
], ids=["same", "empty", "http-unavailable", "different-key", "different-peer", "unknown-binding", "different-binding"])
def test_built_in_vocabulary_recheck_distinguishes_missing_proof_from_change(monkeypatch, case, reason):
    import requests

    from ouroboros import local_model
    from ouroboros.local_model_server import MEASURE_CHAT_PATH

    key = "a" * 64
    binding = dict(confirmed=True, context_window=80_000, process_id=302, port=7777)
    current = binding.copy()
    manager = SimpleNamespace(serving_context_evidence=lambda **_: current.copy())
    reads = []

    def get(session, url, *, headers, timeout, allow_redirects):
        assert not session.trust_env and not allow_redirects and timeout == 0.25
        assert headers == {"Authorization": "Bearer local"}
        reads.append(url)
        if case == "unknown-binding":
            current.update(confirmed=False, process_id=None)
        if case == "different-binding":
            current.update(process_id=987)
        row = dict(process_id=987 if case == "different-peer" else 302,
                   calibration_identity={"different-key": "b" * 64, "empty": "", "different-peer": ""}.get(case, key))
        return SimpleNamespace(status_code=503 if case == "http-unavailable" else 200, json=lambda: row)

    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: 7777)
    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(counter, "_pinned_json_exchange", lambda *_: pytest.fail("recheck opened a payload exchange"))
    with counter.built_in_counter(manager, binding) as (meter, _):
        if reason is None:
            meter.revalidate_vocabulary(key)
        else:
            with pytest.raises(counter.CounterUnavailable, match=f"^{reason}$"):
                meter.revalidate_vocabulary(key)
    assert reads == [f"http://127.0.0.1:7777{MEASURE_CHAT_PATH}"]


def test_a_pending_edit_does_not_open_standalone_transport(monkeypatch, tmp_path):
    monkeypatch.setattr(counter, "standalone_counter", lambda *_: pytest.fail("opened a standalone draft counter"))
    result = memory_budget.measure_main_memory_budget({"OUROBOROS_MODEL": "openai-compatible::example"}, tmp_path,
        pending_edits={"identity": "synthetic draft"})
    assert (result["status"], result["reason"]) == ("unavailable", "pending_counter_unavailable")


@pytest.mark.parametrize("selected,observed_thinking", [("high", False), ("high", True), ("none", False)])
def test_public_proof_uses_main_effort_and_the_same_wire_switch_as_the_measured_input(monkeypatch, selected, observed_thinking):
    from ouroboros import agent_dispatch, settings_scales
    from ouroboros.nano_budget_reference import LEXICAL_COUNT, _CHAT

    def ambient(*_):
        pytest.fail("meter read the task's ambient effort/model")

    monkeypatch.setattr(agent_dispatch, "runtime_setting", ambient)
    monkeypatch.setattr(settings_scales, "runtime_setting", ambient)
    target = dict(provider="openai-compatible", base_url="http://127.0.0.1:8080/v1", resolved_model="example")
    binding = dict(target=target, port=None, process_id="fixture", context_window=80_000)
    count, digest = next(iter(_CHAT[observed_thinking]))
    facts = dict(input_is_exact=True, input_tokens=count, reference_text_tokens=LEXICAL_COUNT,
                 process_id="fixture", context_window=80_000,
                 tokenizer_template_provenance=dict(source="llama_cpp_apply_template", library_version="fixture",
                                                     formatter="apply-template", rendered_prompt_sha256=digest))
    public = []
    manager = SimpleNamespace(probe=lambda item: public.append(item) or facts,
                              measure=lambda *_: pytest.fail("no additional body without a capture"))

    def capture():
        if observed_thinking != (selected != "none"):
            pytest.fail("unproved counter prepared memory")
        raise memory_budget.MeasurementUnavailable("capture_reached")

    expected = "capture_reached" if observed_thinking == (selected != "none") else "reference_mismatch"
    with pytest.raises(memory_budget.MeasurementUnavailable, match=expected):
        memory_budget._measure_variants(manager, capture, binding, 80_000, settings={"OUROBOROS_EFFORT_TASK": selected})
    assert public[0]["reasoning_effort"] == selected and public[0]["tools"] == probe("example", True)["tools"]
    assert public[0].get("chat_template_kwargs") == ({"enable_thinking": False} if selected == "none" else None)


@pytest.mark.parametrize("family", ["qwen35", "gemma4"])
def test_standalone_http_counts_the_public_probe_and_all_budget_envelopes_with_the_same_pinned_vocabulary(
        family, monkeypatch, tmp_path):
    import os
    from pathlib import Path

    from ouroboros import llm_routing
    from scripts import nano_reference_capacity as ci
    from tests._nano_context_fixture import llama_cpp_template_arguments

    sprint = os.getenv("NANO_METER_REFERENCE_SPRINT")
    assets = os.getenv("NANO_METER_REFERENCE_ASSETS")
    if not (sprint or assets):
        pytest.skip("Requires the existing pinned tokenizer/template assets, not weights")
    if sprint:
        monkeypatch.syspath_prepend(str(Path(sprint) / "nano-ref-wheels"))
    assets = Path(assets) if assets else Path(sprint) / "nano-ref-assets"
    _, _, bos, pins = ci.MODELS[family]
    count, tokens = ci.reference_counter({key: ci.read_pin(assets / family / key, pin, "", False)
                                          for key, pin in pins.items()}, bos)

    def rendered(body):
        return count(body["messages"], body.get("tools"), text=True, arguments=llama_cpp_template_arguments(body))

    monkeypatch.setattr(memory_budget, "_round_frame", lambda *_: ([], {"role": "user", "content": "Synthetic host facts."}))
    registry = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}))
    tools = probe("example", True)["tools"]
    variants = [([{"role": "system", "content": "Keep the owner’s words."}, {"role": "user", "content": message}], tools)
                for message in ("Frame", "Frame and synthetic installation details", "Frame and synthetic installation details. "
                                "The greenhouse opens at dawn. " * 12)]

    with server(tmp_path, "stable", "127.0.0.1", functions=(rendered, tokens)) as (port, events):
        monkeypatch.setattr(llm_routing, "resolve_target", lambda *_, **__: dict(
            provider="openai-compatible", base_url=f"http://localhost:{port}/fixture/v1", resolved_model="example"))
        with counter.standalone_counter({}, "openai-compatible::example") as (meter, binding):
            counts, reference = memory_budget._measure_variants(meter, lambda: (variants, registry), binding, 80_000,
                                                                settings={"OUROBOROS_EFFORT_TASK": "high"})
        renders = [(e[4], e[1]) for e in events if e[0].endswith("/apply-template")]
        (preflight, public), (batch, reproof), *private = renders
        assert preflight != batch and public == reproof
        assert len(private) == 3 and all(peer == batch for peer, _ in private)
        assert all(payload["reasoning_effort"] == "high" for _, payload in renders)
        assert reference == family and counts == [tokens(rendered(payload)) for _, payload in private]
        assert memory_budget._budget(80_000, counts)["used_tokens"] > 0


def _tiny_gguf(path, template):
    """A synthetic one-layer llama and a byte vocabulary. No downloaded models or tokenizer assets."""
    import struct

    def pack(fmt, *values):
        return struct.pack("<" + fmt, *values)

    def string(value):
        data = value.encode()
        return pack("Q", len(data)) + data

    def field(name, kind, data):
        return string(name) + pack("I", kind) + data

    tokens = ["<unk>", "<s>", "</s>", *[f"<0x{i:02X}>" for i in range(256)], "▁", "x"]
    fields = [field(name, 8, string(value)) for name, value in {
        "general.architecture": "llama", "tokenizer.ggml.model": "llama", "tokenizer.chat_template": template,
    }.items()]
    fields += [field(name, 4, pack("I", value)) for name, value in {
        "llama.context_length": 1024, "llama.embedding_length": 8, "llama.block_count": 1,
        "llama.feed_forward_length": 16, "llama.attention.head_count": 1, "llama.attention.head_count_kv": 1,
        "llama.rope.dimension_count": 8, "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.unknown_token_id": 0,
    }.items()]
    fields += [field("llama.attention.layer_norm_rms_epsilon", 6, pack("f", 1e-5))]
    for name, kind, data in (
        ("tokens", 8, b"".join(map(string, tokens))),
        ("scores", 6, pack("f" * len(tokens), *([-1.0] * len(tokens)))),
        ("token_type", 5, pack("i" * len(tokens), 2, 3, 3, *([6] * 256), 1, 1)),
    ):
        fields.append(field("tokenizer.ggml." + name, 9, pack("IQ", kind, len(tokens)) + data))

    tensors = {"token_embd.weight": (8, len(tokens)), "output_norm.weight": (8,), "output.weight": (8, len(tokens))}
    tensors.update({"blk.0." + name + ".weight": dims for name, dims in {
        "attn_norm": (8,), "attn_q": (8, 8), "attn_k": (8, 8), "attn_v": (8, 8), "attn_output": (8, 8),
        "ffn_norm": (8,), "ffn_gate": (8, 16), "ffn_down": (16, 8), "ffn_up": (8, 16),
    }.items()})
    directory, weights = [], bytearray()
    for name, dims in tensors.items():
        directory.append(string(name) + pack("I", len(dims)) + pack("Q" * len(dims), *dims) + pack("IQ", 0, len(weights)))
        size = 4 * dims[0] * (dims[1] if len(dims) == 2 else 1)
        weights.extend(bytes(size + (-size % 32)))
    header = b"GGUF" + pack("IQQ", 3, len(tensors), len(fields)) + b"".join(fields + directory)
    path.write_bytes(header + bytes(-len(header) % 32) + weights)


@pytest.mark.parametrize("case", ["bound", "wrong_file", "changed_file", "unreadable_file", "changed_companion",
                                  "different_renderer"])
def test_owned_meter_uses_one_vocabulary_for_all_renders_or_one_serving_counter(tmp_path, monkeypatch, case):
    import os

    pytest.importorskip("llama_cpp")
    pytest.importorskip("fastapi")
    import requests
    import uvicorn
    from llama_cpp.server import app as vendor
    from llama_cpp.server.settings import ModelSettings, ServerSettings

    from ouroboros import local_model, local_model_server as owned, nano_budget_reference as reference

    template = "{{bos_token}}{% if enable_thinking %}thinking!{% endif %}{{tools|tojson}}" \
               "{% for m in messages %}{{m.role}}:{{m.content}}\\n{% endfor %}{{eos_token}}"
    file = tmp_path / "valid.gguf"
    _tiny_gguf(file, template)
    monkeypatch.setattr(vendor, "_llama_proxy", vendor._llama_proxy)
    monkeypatch.delenv("CONFIG_FILE", raising=False)
    # Patch only our tiny model's inference entry: this consumer must never generate.
    monkeypatch.setattr("llama_cpp.Llama.eval", lambda *_: pytest.fail("meter evaluated the model"))
    with monkeypatch.context() as vendor_patch:
        from llama_cpp import llama_chat_format

        for obj, name in ((llama_chat_format, "chat_formatter_to_chat_completion_handler"),
                          (llama_chat_format.Jinja2ChatFormatter, "__call__")):
            vendor_patch.setattr(obj, name, getattr(obj, name))
        owned.install_served_formatter_call()
        app = owned.owned_create_app(vendor.create_app)(server_settings=ServerSettings(api_key="local"),
            model_settings=[ModelSettings(model=str(file), n_gpu_layers=0, n_ctx=1024, verbose=False)])
    live_proxy = vendor._llama_proxy
    live_model = live_proxy._current_model
    events = []

    async def observe(scope, receive, send):
        events.append((scope.get("method"), scope.get("path")))
        await app(scope, receive, send)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        instance = uvicorn.Server(uvicorn.Config(observe, log_level="error", lifespan="off", interface="asgi3"))
        thread = threading.Thread(target=instance.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            _measure_native_cases(case, tmp_path, file, template, port, instance, events, live_proxy, monkeypatch,
                                  owned, reference, local_model, requests, os)
        finally:
            instance.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()
            live_model.close()
            counter._load_vocabulary.cache_clear()


def _measure_native_cases(case, tmp_path, file, template, port, instance, events, proxy, monkeypatch,
                          owned, reference, local_model, requests, os):
    import time

    end = time.monotonic() + 4
    while not instance.started and time.monotonic() < end:
        time.sleep(0.01)
    assert instance.started
    binding = dict(confirmed=True, process_id=os.getpid(), port=port, context_window=1024)
    manager = local_model.LocalModelManager()
    manager._measurement_route = True
    monkeypatch.setattr(manager, "serving_context_evidence", lambda **_: binding)
    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: port)
    monkeypatch.setattr(memory_budget, "_round_frame", lambda *_: ([], {"role": "user", "content": "Synthetic facts."}))
    registry = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}))
    public = probe("local-model", True)
    tools = public["tools"]
    live = f"http://127.0.0.1:{port}" + owned.MEASURE_LOADED_CHAT_PATH
    receive = lambda body: requests.post(live, json=body, headers={"Authorization": "Bearer local"}, timeout=3).json()
    witness = receive(public)
    assert witness["input_is_exact"] and witness["vocab_recipe"]["template"] == template
    from ouroboros.local_model_server import _bound_template_arguments

    with _bound_template_arguments({"enable_thinking": True}):
        formatter = owned.served_chat_formatter(proxy._current_model)
        rendered = formatter(messages=public["messages"], tools=tools, tool_choice="auto").prompt
    assert "thinking!" in rendered  # effective effort reaches the actual Jinja formatter
    expected = (witness["reference_text_tokens"], reference.prompt_sha(rendered), witness["input_tokens"])
    monkeypatch.setattr(reference, "identify", lambda thinking, *values: "tiny-fixture"
                        if thinking and values == expected else None)
    if case == "wrong_file":
        other = tmp_path / "different.gguf"
        _tiny_gguf(other, template)
        file = other  # byte-identical copy still cannot attest the model's loaded file revision
    if case == "different_renderer":
        monkeypatch.setattr(owned, "calibration_key", lambda *_: "not-the-launch-revision")
    variants = [([{"role": "system", "content": "Art fixture."}, {"role": "user", "content": message}], tools)
                for message in ("Frame", "Frame plus installation", "Frame plus installation; новая память.",
                                "Frame plus installation; pending память.")]

    file_unreadable = False
    if case == "unreadable_file":
        original_stat = owned._local_file_identity
        resolved_file = file.resolve()

        def unreadable(path):
            if file_unreadable and path == resolved_file:
                raise PermissionError("fixture: cannot stat the serving file")
            return original_stat(path)

        monkeypatch.setattr(owned, "_local_file_identity", unreadable)

    def capture():
        nonlocal file_unreadable
        if case == "changed_file":
            replacement = tmp_path / "replacement.gguf"
            _tiny_gguf(replacement, template + "new")
            replacement.replace(file)
        if case == "unreadable_file":
            file_unreadable = True
        if case == "changed_companion":
            # The reply-side calibration belongs to the launch's actual model object, not the pathname or pid alone.
            monkeypatch.setattr(proxy, "_current_model", SimpleNamespace())
        return variants, registry

    selected = {"model_path": str(file), "port": port}

    def count(capture, artifact=selected, pending=False):
        with counter.built_in_counter(manager, binding) as (meter, _):
            return memory_budget._measure_variants(meter, capture, binding, 1024, artifact=artifact,
                                                  settings={"OUROBOROS_EFFORT_TASK": "high"}, pending=pending)

    events.clear()
    if case in {"changed_file", "unreadable_file", "changed_companion"}:
        # An observed GGUF replacement differs from losing its stat or the same process's key.
        reason = "route_changed" if case == "changed_file" else "counter_unavailable"
        with pytest.raises(counter.CounterUnavailable, match=f"^{reason}$"):
            count(capture, pending=True)
        expected_events = [("POST", owned.MEASURE_LOADED_CHAT_PATH)]
        if case == "changed_companion":
            expected_events.append(("GET", owned.MEASURE_CHAT_PATH))
        assert events == expected_events  # no private reread or fallback
        return

    if case == "bound":
        first, second = [count(capture, pending=True) for _ in range(2)]
        assert first == second and first[1] == "tiny-fixture" and len(first[0]) == 4
        assert events == [("POST", owned.MEASURE_LOADED_CHAT_PATH), ("GET", owned.MEASURE_CHAT_PATH)] * 2
        assert counter._load_vocabulary.cache_info().misses == 1 and counter._load_vocabulary.cache_info().hits == 1
        events.clear()
        server_counts, _ = count(capture, artifact=None)
        assert first[0][:3] == server_counts and len(server_counts) == 3
        assert events == [("POST", owned.MEASURE_LOADED_CHAT_PATH)] * 5
    else:
        with pytest.raises(memory_budget.MeasurementUnavailable, match="^pending_counter_unavailable$"):
            count(lambda: pytest.fail("missing native proof captured private memory"), pending=True)
        assert events == [("POST", owned.MEASURE_LOADED_CHAT_PATH)]
        measured, family = count(capture)
        assert family == "tiny-fixture" and len(measured) == 3
        assert events == [("POST", owned.MEASURE_LOADED_CHAT_PATH)] * 6
        assert counter._load_vocabulary.cache_info().misses == 0
