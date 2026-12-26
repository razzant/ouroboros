import os
import sys
import types
import unittest
from unittest.mock import patch


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class _FakeOpenAI:
    created = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.closed = 0
        type(self).created.append(self)

    def close(self):
        self.closed += 1


class _FakeDefaultHttpxClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class TestLlmClientRefresh(unittest.TestCase):
    def setUp(self):
        _FakeOpenAI.created.clear()

    def test_construction_does_not_read_credentials(self):
        from ouroboros.llm import LLMClient

        with patch("ouroboros.llm.runtime_setting", side_effect=AssertionError("credential read")):
            LLMClient()

    def test_runtime_client_refreshes_when_env_key_changes(self):
        from ouroboros.credential_refusal import CredentialMissing
        from ouroboros.llm import LLMClient

        fake_openai = types.SimpleNamespace(
            OpenAI=_FakeOpenAI, DefaultHttpxClient=_FakeDefaultHttpxClient,
        )
        with patch.dict(sys.modules, {"openai": fake_openai}):
            client = LLMClient()
            # A keyed route without its key builds no client (credential_refusal.require_key), and the refusal
            # caches nothing: the key that arrives later, and each rotation of it, gets its own client.
            with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False):
                with self.assertRaises(CredentialMissing):
                    client._get_client()

            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-old-key"}, clear=False):
                first = client._get_client()

            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-new-key"}, clear=False):
                second = client._get_client()

        self.assertIsNot(first, second)
        self.assertEqual([made.kwargs["api_key"] for made in _FakeOpenAI.created], ["sk-or-old-key", "sk-or-new-key"])

    def test_explicit_api_key_does_not_track_env_changes(self):
        from ouroboros.llm import LLMClient

        fake_openai = types.SimpleNamespace(
            OpenAI=_FakeOpenAI, DefaultHttpxClient=_FakeDefaultHttpxClient,
        )
        with patch.dict(sys.modules, {"openai": fake_openai}):
            with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False):
                client = LLMClient(api_key="explicit-key")
                first = client._get_client()

            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-new-key"}, clear=False):
                second = client._get_client()

        self.assertIs(first, second)
        self.assertEqual(len(_FakeOpenAI.created), 1)
        self.assertEqual(_FakeOpenAI.created[0].kwargs["api_key"], "explicit-key")

    def test_cached_clients_evict_lru_and_close_on_eviction_and_close(self):
        from ouroboros.llm import (
            LLMClient,
            _MAX_GIGACHAT_CLIENTS,
            _MAX_LOCAL_CLIENTS,
            _MAX_REMOTE_CLIENTS,
        )

        class _Closeable:
            def __init__(self, tag, *, fail=False):
                self.tag = tag
                self.fail = fail
                self.closed = 0

            def close(self):
                self.closed += 1
                if self.fail:
                    raise RuntimeError("close boom")

        with LLMClient() as client:
            remote_created = []
            with patch.object(
                client,
                "_new_remote_client",
                side_effect=lambda target: remote_created.append(_Closeable(target["api_key"])) or remote_created[-1],
            ):
                first_target = {"provider": "openrouter", "base_url": "https://x", "api_key": "k-0"}
                first = client._get_remote_client(first_target)
                for i in range(1, _MAX_REMOTE_CLIENTS):
                    client._get_remote_client({"provider": "openrouter", "base_url": "https://x", "api_key": f"k-{i}"})
                # Touch k-0 so k-1 becomes the least-recently-used entry.
                self.assertIs(client._get_remote_client(first_target), first)
                client._get_remote_client({"provider": "openrouter", "base_url": "https://x", "api_key": "k-extra"})
                self.assertEqual(len(client._remote_clients), _MAX_REMOTE_CLIENTS)
                self.assertEqual(first.closed, 0)
                self.assertEqual(remote_created[1].closed, 1)

            local_created = []
            ports = iter(range(18000, 18000 + _MAX_LOCAL_CLIENTS + 1))
            fake_openai = types.SimpleNamespace(OpenAI=lambda **kw: local_created.append(_Closeable(kw["base_url"])) or local_created[-1])
            with (
                patch.dict(sys.modules, {"openai": fake_openai}),
                patch("ouroboros.local_model.local_dispatch_port", side_effect=lambda: next(ports)),
                patch("ouroboros.net_transport.local_http_client", return_value=object()),
                patch("ouroboros.net_transport.observe_sends", side_effect=lambda c: c),
            ):
                for _ in range(_MAX_LOCAL_CLIENTS + 1):
                    client._get_local_client()
            self.assertEqual(len(client._local_clients), _MAX_LOCAL_CLIENTS)
            self.assertEqual(local_created[0].closed, 1)

            giga_created = []
            with (
                patch.object(
                    client,
                    "_new_gigachat_client",
                    side_effect=lambda target, **_kw: giga_created.append(_Closeable(target["api_key"])) or giga_created[-1],
                ),
                patch("ouroboros.llm_gigachat._bind_library_requests", side_effect=lambda c: c),
            ):
                for i in range(_MAX_GIGACHAT_CLIENTS + 1):
                    client._get_gigachat_client({"api_key": f"g-{i}"})
            self.assertEqual(len(client._gigachat_clients), _MAX_GIGACHAT_CLIENTS)
            self.assertEqual(giga_created[0].closed, 1)

            # Inject one failing closer to verify close() still closes siblings and empties every cache.
            boom = _Closeable("boom", fail=True)
            client._remote_clients[("boom",)] = boom

        self.assertEqual(client._remote_clients, {})
        self.assertEqual(client._local_clients, {})
        self.assertEqual(client._gigachat_clients, {})
        self.assertEqual(boom.closed, 1)
        self.assertTrue(all(c.closed == 1 for c in remote_created))
        self.assertTrue(all(c.closed == 1 for c in local_created))
        self.assertTrue(all(c.closed == 1 for c in giga_created))
        # Idempotent second close.
        client.close()
        self.assertEqual(boom.closed, 1)

    def test_lru_eviction_defers_close_until_in_flight_sender_finishes(self):
        import threading
        from ouroboros.llm import LLMClient, _MAX_REMOTE_CLIENTS

        entered = threading.Event()
        release = threading.Event()
        closed_during_send = []

        class _InFlightSdk:
            def __init__(self, tag):
                self.tag = tag
                self.closed = 0
                self.timeout = 10.0

            def close(self):
                self.closed += 1

        created = []
        client = LLMClient()
        try:
            with patch.object(
                client,
                "_new_remote_client",
                side_effect=lambda target: created.append(_InFlightSdk(target["api_key"])) or created[-1],
            ), patch.object(
                client,
                "_build_remote_kwargs",
                return_value={"model": "m", "messages": []},
            ), patch.object(
                client,
                "_normalize_remote_response",
                return_value=({"role": "assistant", "content": "ok"}, {}),
            ), patch(
                "ouroboros.llm_routing._create_fn",
                side_effect=lambda sdk, _t: sdk,
            ), patch(
                "ouroboros.llm_routing._reply_dict",
                return_value={},
            ), patch(
                "ouroboros.llm_ollama.is_ollama",
                return_value=False,
            ), patch(
                "ouroboros.llm_ollama.route_notices",
                return_value={},
            ):
                def slow_send(sdk, _kwargs, _target):
                    entered.set()
                    assert release.wait(10)
                    closed_during_send.append(sdk.closed)
                    return {}

                with patch.object(client, "_create_chat_completion_with_retries", side_effect=slow_send):
                    first_target = {"provider": "openrouter", "base_url": "https://x", "api_key": "k-0"}
                    results = []
                    worker = threading.Thread(
                        target=lambda: results.append(client._chat_remote(first_target, [], None, "medium", 16, "auto")),
                    )
                    worker.start()
                    self.assertTrue(entered.wait(10))
                    for i in range(1, _MAX_REMOTE_CLIENTS + 1):
                        client._get_remote_client({"provider": "openrouter", "base_url": "https://x", "api_key": f"k-{i}"})
                    self.assertEqual(created[0].closed, 0, "eviction must not close an in-flight SDK client")
                    release.set()
                    worker.join(timeout=10)
                    self.assertFalse(worker.is_alive())
                    self.assertEqual(closed_during_send, [0])
                    self.assertEqual(created[0].closed, 1)
        finally:
            release.set()
            client.close()

    def test_concurrent_close_during_factory_keeps_client_out_of_closed_cache(self):
        import threading
        from ouroboros.llm import LLMClient

        in_factory = threading.Event()
        allow_factory_return = threading.Event()
        sdk_closed = threading.Event()

        class _BarrierSdk:
            def __init__(self):
                self.closed = 0
                self.timeout = 10.0

            def close(self):
                self.closed += 1
                sdk_closed.set()

        sdk = _BarrierSdk()
        client = LLMClient()

        def slow_factory(_target):
            in_factory.set()
            assert allow_factory_return.wait(10)
            return sdk

        try:
            with patch.object(client, "_new_remote_client", side_effect=slow_factory), patch.object(
                client, "_build_remote_kwargs", return_value={"model": "m", "messages": []},
            ), patch.object(
                client, "_create_chat_completion_with_retries", return_value={},
            ), patch.object(
                client, "_normalize_remote_response", return_value=({"role": "assistant", "content": "ok"}, {}),
            ), patch("ouroboros.llm_routing._create_fn", return_value=lambda **_k: None), patch(
                "ouroboros.llm_routing._reply_dict", return_value={},
            ), patch("ouroboros.llm_ollama.is_ollama", return_value=False), patch(
                "ouroboros.llm_ollama.route_notices", return_value={},
            ):
                done = []
                worker = threading.Thread(
                    target=lambda: done.append(
                        client._chat_remote({"provider": "openrouter", "base_url": "https://x", "api_key": "k-race"},
                                            [], None, "medium", 16, "auto")
                    ),
                )
                worker.start()
                self.assertTrue(in_factory.wait(10))
                # close() runs while factory() is outside the lock.
                client.close()
                allow_factory_return.set()
                worker.join(timeout=10)
                self.assertFalse(worker.is_alive())
                self.assertEqual(len(done), 1)
                self.assertEqual(client._remote_clients, {}, "concurrent factory() must not repopulate a closed cache")
                self.assertTrue(sdk_closed.wait(5))
                self.assertEqual(sdk.closed, 1)
        finally:
            allow_factory_return.set()
            client.close()

    def test_pause_abandoned_cached_client_stays_open_across_split_runner_close(self):
        import pathlib
        import tempfile
        import threading
        from ouroboros import owner_pause, usage_accounting as ua
        from ouroboros._usage_wait import receiver_abandonable
        from ouroboros.llm import LLMClient
        from ouroboros.model_wait import ModelWaitInterrupted
        import copy
        from supervisor.worker_process import run_worker_task

        class _Response:
            def __init__(self, *, text: str = "ok") -> None:
                self._payload = {
                    "choices": [{"message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 2, "cost": 0.0},
                }
            def model_dump(self):
                return copy.deepcopy(self._payload)

        def _target():
            return {"provider": "openai", "base_url": "https://api.openai.com/v1",
                    "usage_model": "openai/gpt-5.2", "resolved_model": "gpt-5.2"}

        entered = threading.Event()
        release = threading.Event()
        closed_at_sender_finish = []
        sdk_closed = threading.Event()
        captured_sender = []

        class _TrackedSdk:
            def __init__(self):
                self.closed = 0
                self.timeout = 10.0
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=self._send),
                )

            def _send(self, **_kwargs):
                entered.set()
                assert release.wait(20)
                closed_at_sender_finish.append(self.closed)
                return _Response(text="late cached answer")

            def close(self):
                self.closed += 1
                sdk_closed.set()

        sdk = _TrackedSdk()
        runner_llm = LLMClient(api_key="unused")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = pathlib.Path(td)
            other = root / "other"
            (root / "logs").mkdir()
            (other / "logs").mkdir(parents=True)
            from ouroboros import store_connections
            from ouroboros.task_results import STATUS_RUNNING, write_task_result

            write_task_result(other, "split-pause", STATUS_RUNNING)
            scope = ua.UsageScope(drive_root=other, task_id="split-pause", root_task_id="split-pause",
                                  category="main", source="test")

            def handle_task(_task):
                with (patch.object(runner_llm, "_resolve_remote_target", return_value=_target()),
                      patch.object(runner_llm, "_new_remote_client", return_value=sdk),
                      patch.object(runner_llm, "_build_remote_kwargs", return_value={"model": "gpt-5.2", "messages": []}),
                      patch.object(ua, "estimate_cost_optional", return_value=0.1),
                      ua.usage_scope(scope), receiver_abandonable(), ua.physical_attempt_limit(1)):
                    def trigger_pause():
                        if entered.wait(15):
                            owner_pause.install_fence(other, "split-pause", request_id="pause-1")
                    pauser = threading.Thread(target=trigger_pause, daemon=True)
                    pauser.start()
                    try:
                        runner_llm.chat([], "m", no_proxy=False)
                    except ModelWaitInterrupted as exc:
                        captured_sender.append(getattr(exc, "model_sender_future", None))
                        return []
                    finally:
                        pauser.join(timeout=5)
                return []

            temp_runner = types.SimpleNamespace(llm=runner_llm, handle_task=handle_task)
            base_agent = types.SimpleNamespace(owner_wait_callback=None)
            out_q = types.SimpleNamespace(put=lambda _x: None)
            try:
                with patch("ouroboros.agent.make_agent", return_value=temp_runner):
                    run_worker_task(
                        base_agent,
                        {"id": "split-pause", "chat_id": 1, "text": "hi", "drive_root": str(other),
                         "_execution_owner": {"kind": "pooled", "lane": "project"}},
                        wid=0, out_q=out_q, repo_dir=str(root), drive_root=str(root),
                    )
                self.assertEqual(len(captured_sender), 1)
                self.assertIsNotNone(captured_sender[0], "real _usage_wait.model_send must attach model_sender_future")
                self.assertEqual(runner_llm._remote_clients, {})
                self.assertEqual(sdk.closed, 0, "close() must defer closing a Pause-abandoned SDK client")
                release.set()
                captured_sender[0].result(timeout=20)
                self.assertTrue(sdk_closed.wait(10), "deferred SDK client must close once the abandoned sender finishes")
                self.assertEqual(closed_at_sender_finish, [0])
                self.assertEqual(sdk.closed, 1)
            finally:
                release.set()
                runner_llm.close()
                for db in (other / "state" / "current.sqlite", other / "state" / "usage.sqlite"):
                    try:
                        store_connections.close_connections(db)
                    except Exception:
                        pass

    def test_gigachat_overlapping_sends_defer_close_until_last_finishes(self):
        import threading
        from ouroboros import credential_refusal, llm_gigachat
        from ouroboros.llm import LLMClient

        client = LLMClient(api_key="unused")
        entered = {"send-1": threading.Event(), "send-2": threading.Event()}
        release = {"send-1": threading.Event(), "send-2": threading.Event()}
        created = []

        class _FakeGigaSdk:
            def __init__(self):
                self.closed = 0

            def chat(self, payload):
                tag = payload["messages"][-1]["content"]
                if tag in entered:
                    entered[tag].set()
                    assert release[tag].wait(10), f"timed out waiting to release {tag}"
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=f"reply-{tag}", function_call=None))],
                    usage=types.SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
                )

            def close(self):
                self.closed += 1

        def _factory(*_args, **_kwargs):
            inst = _FakeGigaSdk()
            created.append(inst)
            return inst

        target = {
            "provider": "gigachat", "resolved_model": "GigaChat-2", "usage_model": "gigachat/GigaChat-2",
            "api_key": "creds", "base_url": "https://gigachat.local/v1", "scope": "GIGACHAT_API_PERS",
            "verify_ssl_certs": True, "connection": "giga-overlap",
        }
        results = {}
        errors = []

        def _run_send(tag):
            try:
                msg, _usage = client._chat_gigachat(dict(target), [{"role": "user", "content": tag}], None, "none", 32, "auto")
                results[tag] = msg["content"]
            except BaseException as exc:
                errors.append((tag, exc))

        try:
            with (patch.object(client, "_new_gigachat_client", side_effect=_factory),
                  patch.object(llm_gigachat, "_bind_library_requests", side_effect=lambda c: c),
                  patch.object(credential_refusal, "gigachat_effective_access_token", return_value="tok-1")):
                # Prewarm the cached GigaChat client once so both overlapping sends share the same instance.
                warm_msg, _ = client._chat_gigachat(dict(target), [{"role": "user", "content": "warm"}], None, "none", 32, "auto")
                self.assertEqual(warm_msg["content"], "reply-warm")
                self.assertEqual(len(created), 1)
                sdk = created[0]

                t1 = threading.Thread(target=_run_send, args=("send-1",), daemon=True)
                t2 = threading.Thread(target=_run_send, args=("send-2",), daemon=True)
                t1.start()
                self.assertTrue(entered["send-1"].wait(10))
                t2.start()
                self.assertTrue(entered["send-2"].wait(10))
                self.assertEqual(len(created), 1)

                client.close()
                self.assertEqual(client._gigachat_clients, {})
                self.assertEqual(sdk.closed, 0, "close() must wait while two GigaChat sends are active")

                release["send-1"].set()
                t1.join(timeout=10)
                self.assertFalse(t1.is_alive())
                self.assertEqual(results.get("send-1"), "reply-send-1")
                self.assertEqual(sdk.closed, 0, "close() must wait until the second GigaChat send also finishes")

                release["send-2"].set()
                t2.join(timeout=10)
                self.assertFalse(t2.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(results, {"send-1": "reply-send-1", "send-2": "reply-send-2"})
                self.assertEqual(sdk.closed, 1)
        finally:
            for ev in release.values():
                ev.set()
            client.close()
