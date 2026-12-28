"""Smoke tests for VLM (Vision Language Model) support."""

import sys
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pathlib
import pytest

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def _hang_in_provider_call(ready):
    """Child side, installed before the real child entry: the direct provider call names its process, then never
    returns, so only the parent's timeout and kill can end this child."""
    import threading

    from ouroboros.llm import LLMClient

    def chat(self, **_kwargs):
        pathlib.Path(f"{ready}.tmp").write_text(str(os.getpid()), encoding="utf-8")
        os.replace(f"{ready}.tmp", ready)
        threading.Event().wait()

    LLMClient.chat = chat


def test_vision_query_with_timeout_returns_without_waiting_for_hung_worker(monkeypatch, tmp_path):
    """The real wrapper, child entry, tracked runner, timeout and kill. The child's start-up is not the window
    (#1895): the real ``communicate`` timeout runs once the child is inside a provider call that never returns,
    so returning at all proves the caller did not wait for it."""
    import signal
    import subprocess
    import threading

    import ouroboros.tools.vision as vision
    from ouroboros.tools import shell, shell_process

    monkeypatch.setattr(vision, "NESTED_SETTLEMENT_MARGIN_SEC", 0.05)
    registry = set()
    monkeypatch.setattr(shell_process, "_active_subprocesses", registry)
    ready, seen, kills, fired = tmp_path / "provider-entered", {}, [], []
    entered, settled = threading.Event(), threading.Event()
    original_run, original_kill = shell._tracked_subprocess_run, shell_process._kill_process_group

    original_communicate = subprocess.Popen.communicate
    def communicate(self, input=None, timeout=None):
        # The same process drains its pipes after the kill. Keep the live provider, its ancestry and the first timeout.
        if self is seen.get("proc") or "_hang_in_provider_call" not in str(self.args):
            return original_communicate(self, input, timeout)
        seen.update(proc=self, window=timeout)
        limit = time.monotonic() + 120  # start-up only: a bound for a child that never gets there
        while not ready.exists():
            if self.poll() is not None or time.monotonic() > limit:
                self.kill()
                _out, err = original_communicate(self, timeout=10)
                pytest.fail(f"the vision child never entered its provider call (exit {self.returncode}): "
                            f"{err[-2000:]}")
            time.sleep(0.01)
        seen["provider_pid"] = int(ready.read_text(encoding="utf-8"))
        if os.name == "nt":  # a venv's python.exe is a launcher: the interpreter it starts names itself
            import psutil

            seen["provider"] = psutil.Process(seen["provider_pid"])
            seen["ancestry"] = {parent.pid for parent in seen["provider"].parents()}
        entered.set()
        try:
            return original_communicate(self, input, timeout)
        except subprocess.TimeoutExpired as exc:
            seen["expired"] = exc
            raise

    def kill(proc, **how):
        kills.append(proc.poll())  # None: the child was still running when the timeout's kill began
        return original_kill(proc, **how)

    def run(argv, **kwargs):
        seen.update(forwarded=kwargs["timeout"], ipc=pathlib.Path(argv[-1]).parent)
        child = list(argv)
        child[2] = f"import runpy; runpy.run_path({__file__!r})['_hang_in_provider_call']({str(ready)!r}); " + argv[2]
        with monkeypatch.context() as patch:
            patch.setattr(subprocess.Popen, "communicate", communicate)
            return original_run(child, **kwargs)

    def watchdog():
        # The test's own bound, independent of the code under test: its firing is the failure.
        if entered.wait(150) and not settled.wait(30):
            fired.append(seen["proc"].pid)
            seen["proc"].kill()

    monkeypatch.setattr(shell, "_tracked_subprocess_run", run)
    monkeypatch.setattr(shell_process, "_kill_process_group", kill)
    guard = threading.Thread(target=watchdog, name="vision-timeout-watchdog", daemon=True)
    guard.start()
    outcome = None
    try:
        vision._vision_query_with_timeout(None, prompt="x", images=[], model="m", timeout=0.01)
    except Exception as exc:  # judged below, after the watchdog's verdict
        outcome = exc
    finally:
        settled.set()
        entered.set()
        guard.join()
        proc = seen.get("proc")
        alive = proc is not None and proc.poll() is None
        if alive:
            proc.kill()  # whatever failed, the test's own child never outlives it
            proc.wait(10)
        provider, provider_alive = seen.get("provider"), False
        if provider is not None:  # the interpreter behind the launcher: the tree kill must have reached it
            import psutil

            try:
                provider.wait(10)  # a killed process is gone a moment after the kill returns
            except psutil.TimeoutExpired:
                provider_alive = True
                provider.kill()  # judged below; it never outlives the test either
    assert not fired, f"the real timeout never ended the hung child; the test's watchdog did ({outcome!r})"
    assert isinstance(outcome, TimeoutError) and outcome.__cause__ is seen.get("expired"), outcome
    assert seen["forwarded"] == seen["window"] == pytest.approx(0.01 + 0.05), seen
    assert seen["provider_pid"] == proc.pid or proc.pid in seen.get("ancestry", ()), \
        "readiness came from this tracked child"
    assert not alive and kills == [None], (alive, kills)  # killed while running, never a voluntary exit
    assert not provider_alive, "the timeout's kill ended the interpreter behind the launcher too"
    if os.name != "nt":
        assert proc.returncode == -signal.SIGKILL, proc.returncode
    else:  # native Windows termination is not qualified by this run
        assert proc.returncode not in (None, 0), proc.returncode
    assert not registry and not seen["ipc"].exists(), (registry, seen["ipc"])


@pytest.mark.parametrize("name", ["analyze_screenshot", "vlm_query"])
def test_explicit_vision_tools_wait_on_task_time_across_routes(monkeypatch, name):
    from ouroboros import loop_tool_execution as loop_tools
    from ouroboros.config import NESTED_SETTLEMENT_MARGIN_SEC
    from ouroboros.tools import vision

    monkeypatch.setenv("OUROBOROS_VISION_CAPTION_TIMEOUT_SEC", "1000")
    monkeypatch.setattr(loop_tools, "load_settings", lambda: {"OUROBOROS_TOOL_TIMEOUT_SEC": 600})
    by_name = {tool.name: tool for tool in vision.get_tools()}
    tools = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}), get_timeout=lambda key: by_name[key].timeout_sec)
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: 800)
    assert loop_tools._get_tool_timeout(tools, name, {"model": "api-model"}) == 800 + 2 * NESTED_SETTLEMENT_MARGIN_SEC
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: None)
    assert loop_tools._get_tool_timeout(tools, name, {"model": "api-model"}) is None
    assert by_name["view_image"].timeout_sec == 30


def test_vlm_child_settlement_window_is_above_provider_bound(monkeypatch):
    import json
    import types

    from ouroboros.config import NESTED_SETTLEMENT_MARGIN_SEC
    from ouroboros.tools import shell
    from ouroboros.tools.vision import _vision_query_with_timeout

    captured = {}

    def fake_run(_argv, **kwargs):
        payload_path = _argv[-1]
        with open(payload_path, encoding="utf-8") as fh:
            captured["payload"] = json.load(fh)
        captured["child_timeout"] = kwargs["timeout"]
        return types.SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"receipt_id": captured["payload"]["_receipt_id"],
                               "custody": None, "capture": None, "kind": "success", "text": "done", "usage": {},
                               "ledger_attempt_ids": [], "error": "", "problem": {}, "operation_id": "",
                               "model_role": "vision", "route": {}, "unknown": False, "control_reason": "",
                               "model_result": None}),
            stderr="",
        )

    monkeypatch.setattr(shell, "_tracked_subprocess_run", fake_run)
    text, _usage = _vision_query_with_timeout(
        None, prompt="x", images=[], model="m", timeout=7,
    )

    assert text == "done"
    assert captured["payload"]["timeout"] == 7
    assert captured["child_timeout"] == 7 + NESTED_SETTLEMENT_MARGIN_SEC


def test_vlm_nested_windows_fit_inside_owner_deadline(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    import ouroboros.loop_tool_execution as loop_tools
    from ouroboros.config import NESTED_SETTLEMENT_MARGIN_SEC
    from ouroboros.tools import vision, vision_process

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "0")
    monkeypatch.setenv("OUROBOROS_VISION_CAPTION_TIMEOUT_SEC", "90")
    monkeypatch.delenv("OUROBOROS_TOOL_TIMEOUT_SEC", raising=False)
    monkeypatch.setattr(loop_tools, "load_settings", lambda: {})
    ctx = SimpleNamespace(event_queue=None, task_metadata={
        "deadline_at": (datetime.now(timezone.utc) + timedelta(seconds=100)).isoformat(),
    })
    sent = []
    monkeypatch.setattr(vision_process, "run_vision_child", lambda **kw: sent.append(kw) or ("ok", {}))
    vision._send_vision_query(ctx, None, "vision-call", prompt="read", images=[], model="api-model")
    provider_timeout = sent[0]["timeout"]
    tools = SimpleNamespace(_ctx=ctx, get_timeout=lambda _name: 150)
    outer_timeout = loop_tools._get_tool_timeout(tools, "vlm_query")

    assert 0 < provider_timeout <= 40
    assert provider_timeout + NESTED_SETTLEMENT_MARGIN_SEC <= sent[0]["child_timeout"] < outer_timeout <= 100


def test_vlm_does_not_start_inside_nested_settlement_reserve(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from ouroboros.tools import vision, vision_process

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "120")
    monkeypatch.setenv("OUROBOROS_VISION_CAPTION_TIMEOUT_SEC", "90")
    ctx = SimpleNamespace(task_metadata={
        "deadline_at": (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat(),
    })

    monkeypatch.setattr(vision_process, "run_vision_child", lambda **kw: pytest.fail("spent window started a child"))
    with pytest.raises(TimeoutError, match="window exhausted"):
        vision._send_vision_query(ctx, None, "vision-call", prompt="read", images=[], model="api-model")


class TestLLMVisionQuery(unittest.TestCase):
    """Test LLMClient.vision_query() message format."""

    def test_vision_query_url_format(self):
        """vision_query builds correct message format for URL images."""
        from ouroboros.llm import LLMClient

        client = LLMClient(api_key="test-key")

        captured_messages = []

        def mock_chat(messages, model, tools=None, reasoning_effort="low", max_tokens=1024, tool_choice="auto", **kwargs):
            captured_messages.extend(messages)
            return {"content": "I see a test image."}, {"prompt_tokens": 10, "completion_tokens": 5}

        client.chat = mock_chat

        text, usage = client.vision_query(
            prompt="What do you see?",
            images=[{"url": "https://example.com/test.png"}],
            model="anthropic/claude-sonnet-4.6",
        )

        self.assertEqual(text, "I see a test image.")
        self.assertEqual(len(captured_messages), 1)
        content = captured_messages[0]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(len(content), 2)
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[0]["text"], "What do you see?")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertIn("url", content[1]["image_url"])
        self.assertEqual(content[1]["image_url"]["url"], "https://example.com/test.png")

    def test_vision_query_base64_format(self):
        """vision_query builds correct data URI for base64 images."""
        from ouroboros.llm import LLMClient

        client = LLMClient(api_key="test-key")
        captured_messages = []

        def mock_chat(messages, model, tools=None, reasoning_effort="low", max_tokens=1024, tool_choice="auto", **kwargs):
            captured_messages.extend(messages)
            return {"content": "Base64 image description."}, {}

        client.chat = mock_chat

        fake_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        text, _ = client.vision_query(
            prompt="Describe this.",
            images=[{"base64": fake_b64, "mime": "image/png"}],
        )

        self.assertEqual(text, "Base64 image description.")
        content = captured_messages[0]["content"]
        image_part = content[1]
        self.assertTrue(image_part["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertIn(fake_b64, image_part["image_url"]["url"])

    def test_vision_query_multiple_images(self):
        """vision_query handles multiple images in one call."""
        from ouroboros.llm import LLMClient

        client = LLMClient(api_key="test-key")
        captured_messages = []

        def mock_chat(messages, model, tools=None, reasoning_effort="low", max_tokens=1024, tool_choice="auto", **kwargs):
            captured_messages.extend(messages)
            return {"content": "Two images."}, {}

        client.chat = mock_chat

        client.vision_query(
            prompt="Compare these images.",
            images=[
                {"url": "https://example.com/img1.png"},
                {"url": "https://example.com/img2.png"},
            ],
        )

        content = captured_messages[0]["content"]
        self.assertEqual(len(content), 3)  # text + 2 images

    def test_vision_query_empty_images(self):
        """vision_query works with no images (just text)."""
        from ouroboros.llm import LLMClient

        client = LLMClient(api_key="test-key")

        def mock_chat(messages, model, tools=None, reasoning_effort="low", max_tokens=1024, tool_choice="auto", **kwargs):
            return {"content": "Text only."}, {}

        client.chat = mock_chat

        text, _ = client.vision_query(prompt="Hello", images=[])
        self.assertEqual(text, "Text only.")

    def test_vision_query_forces_short_no_proxy_timeout(self):
        """vision_query uses a one-shot client timeout instead of the global tool timeout."""
        from ouroboros.llm import LLMClient

        client = LLMClient(api_key="test-key")
        captured = {}

        def mock_chat(**kwargs):
            captured.update(kwargs)
            return {"content": "ok"}, {}

        client.chat = mock_chat

        text, _ = client.vision_query(prompt="Hello", images=[], reasoning_effort="medium", timeout=75.0)

        self.assertEqual(text, "ok")
        self.assertEqual(captured["reasoning_effort"], "medium")
        self.assertTrue(captured["no_proxy"])
        self.assertEqual(captured["timeout"], 75.0)


    def test_downscale_image_enforces_provider_byte_cap(self):
        from PIL import Image
        import io
        import random
        from unittest.mock import patch

        from ouroboros.tools import vision

        rng = random.Random(0)
        raw_pixels = bytes(rng.getrandbits(8) for _ in range(256 * 256 * 3))
        img = Image.frombytes("RGB", (256, 256), raw_pixels)
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        with patch.object(vision, "_VLM_MAX_PROVIDER_BYTES", 20_000):
            capped, mime = vision._downscale_image_for_vlm(buf.getvalue(), "image/png")

        self.assertEqual(mime, "image/jpeg")
        self.assertLessEqual(len(capped), 20_000)


class TestAnalyzeScreenshotTool(unittest.TestCase):
    """Test the analyze_screenshot tool."""

    def _make_ctx(self, with_screenshot=True):
        from ouroboros.tools.registry import ToolContext, BrowserState
        ctx = MagicMock(spec=ToolContext)
        ctx.browser_state = BrowserState()
        ctx.event_queue = None
        ctx.task_id = "test-task"
        ctx.current_task_type = "task"
        if with_screenshot:
            ctx.browser_state.last_screenshot_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        else:
            ctx.browser_state.last_screenshot_b64 = None
        return ctx

    def test_no_screenshot_returns_warning(self):
        """analyze_screenshot returns warning when no screenshot available."""
        from ouroboros.tools.vision import _analyze_screenshot

        ctx = self._make_ctx(with_screenshot=False)
        result = _analyze_screenshot(ctx, prompt="What do you see?")
        self.assertIn("⚠️", result)
        self.assertIn("screenshot", result.lower())

    def test_analyze_screenshot_calls_vlm(self):
        """analyze_screenshot calls VLM with the screenshot base64."""
        from ouroboros.tools.vision import _analyze_screenshot

        ctx = self._make_ctx(with_screenshot=True)

        with patch("ouroboros.tools.vision._get_llm_client") as mock_get_client, \
             patch("ouroboros.tools.vision_process.run_vision_child") as mock_vlm:
            mock_client = MagicMock()
            mock_client.default_model.return_value = "openai/gpt-5.5"
            mock_get_client.return_value = mock_client
            mock_vlm.return_value = ("Beautiful UI.", {"prompt_tokens": 100, "completion_tokens": 20})

            result = _analyze_screenshot(ctx, prompt="Describe the UI.")

        self.assertEqual(result, "Beautiful UI.")
        mock_vlm.assert_called_once()
        call_kwargs = mock_vlm.call_args
        # Check that base64 image was passed
        images = call_kwargs[1].get("images") or call_kwargs[0][1]
        self.assertEqual(len(images), 1)
        self.assertIn("base64", images[0])
        # The VLM call never goes to a route confirmed unable to see; with no
        # metadata at all the configured route is unknown and is called.
        from ouroboros.provider_models import supports_vision
        self.assertIsNot(supports_vision(call_kwargs[1]["model"]), False)
        self.assertEqual(call_kwargs[1]["reasoning_effort"], "medium")
        from ouroboros.deadline_utils import main_transport_timeout_sec
        self.assertEqual(call_kwargs[1]["timeout"], main_transport_timeout_sec(call_kwargs[1]["model"], None))
        self.assertIsNone(call_kwargs[1]["child_timeout"])

    def test_analyze_screenshot_failure_is_tool_error_prefixed(self):
        from ouroboros.tools.vision import _analyze_screenshot
        from ouroboros.loop_tool_execution import _extract_result_metadata, _typed_execution_failure
        from ouroboros.tools.tool_result import LegacyTextResultAdapter

        ctx = self._make_ctx(with_screenshot=True)
        with patch("ouroboros.tools.vision._get_llm_client") as mock_get_client, \
             patch("ouroboros.tools.vision._vision_query_with_timeout") as mock_vlm:
            mock_client = MagicMock()
            mock_client.default_model.return_value = "openai/gpt-5.5"
            mock_get_client.return_value = mock_client
            mock_vlm.side_effect = RuntimeError("provider failed")

            result = _analyze_screenshot(ctx, prompt="Describe the UI.")

        self.assertTrue(result.startswith("⚠️ VLM_ANALYSIS_FAILED"))
        self.assertTrue(_typed_execution_failure(True, LegacyTextResultAdapter.from_text("analyze_screenshot", result)))
        self.assertEqual(_extract_result_metadata("analyze_screenshot", result, True)["status"], "vlm_error")


class TestVlmQueryTool(unittest.TestCase):
    """Test the vlm_query tool."""

    def _make_ctx(self):
        from ouroboros.tools.registry import ToolContext, BrowserState
        ctx = MagicMock(spec=ToolContext)
        ctx.browser_state = BrowserState()
        ctx.event_queue = None
        ctx.task_id = "test-task"
        ctx.current_task_type = "task"
        return ctx

    def test_vlm_query_requires_image(self):
        """vlm_query returns error when no image provided."""
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()
        result = _vlm_query(ctx, prompt="What is this?")
        self.assertIn("⚠️", result)

    def test_vlm_query_with_url(self):
        """vlm_query calls VLM with URL image."""
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()

        with patch("ouroboros.tools.vision._get_llm_client") as mock_get_client, \
             patch("ouroboros.tools.vision._vision_query_with_timeout") as mock_vlm:
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client
            mock_vlm.return_value = ("A logo.", {})

            result = _vlm_query(ctx, prompt="What is the logo?", image_url="https://example.com/logo.png")

        self.assertEqual(result, "A logo.")
        call_kwargs = mock_vlm.call_args
        images = call_kwargs[1].get("images") or call_kwargs[0][1]
        self.assertEqual(images[0]["url"], "https://example.com/logo.png")

    def _make_uploads_dir(self):
        """Create a temp uploads directory and patch _allowed_file_roots to point there."""
        import tempfile
        tmpdir = tempfile.mkdtemp()
        uploads = pathlib.Path(tmpdir) / "uploads"
        uploads.mkdir()
        return tmpdir, uploads

    @staticmethod
    def _jail(folder):
        """A configured home jail: nothing outside it is read (§6.1's wider reach: test_relative_image_paths)."""
        return patch.dict("os.environ", {"OUROBOROS_USER_FILES_ROOT": str(folder)})

    def test_vlm_query_with_file_path(self):
        """vlm_query reads a local PNG from uploads dir and passes base64 to VLM."""
        import base64 as b64mod
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()

        # A GENUINELY decodable 1x1 PNG. The hand-rolled literal that lived here
        # was labelled "minimal valid" but carried a broken IDAT stream; it only
        # passed because nothing decoded it. The payload builder now rejects an
        # undecodable image at build time (a truncated PNG used to reach the
        # provider and come back as a non-retryable 400), so the fixture has to
        # be a real picture.
        import io as _io
        from PIL import Image as _Image
        _buf = _io.BytesIO()
        _Image.new("RGB", (1, 1), (255, 0, 0)).save(_buf, format="PNG")
        png_bytes = _buf.getvalue()

        tmpdir, uploads = self._make_uploads_dir()
        img_path = uploads / "test.png"
        img_path.write_bytes(png_bytes)

        try:
            with patch("ouroboros.tools.vision._allowed_file_roots", return_value=[uploads]):
                with patch("ouroboros.tools.vision._get_llm_client") as mock_get_client, \
                     patch("ouroboros.tools.vision._vision_query_with_timeout") as mock_vlm:
                    mock_client = MagicMock()
                    mock_get_client.return_value = mock_client
                    mock_vlm.return_value = ("A small PNG.", {})

                    result = _vlm_query(ctx, prompt="What is this?", file_path=str(img_path))

            self.assertEqual(result, "A small PNG.")
            call_kwargs = mock_vlm.call_args
            images = call_kwargs[1].get("images") or call_kwargs[0][1]
            self.assertEqual(len(images), 1)
            self.assertIn("base64", images[0])
            self.assertEqual(images[0]["mime"], "image/png")
            self.assertEqual(b64mod.b64decode(images[0]["base64"]), png_bytes)
        finally:
            import shutil
            shutil.rmtree(tmpdir)

    def test_vlm_query_file_not_found(self):
        """vlm_query returns error for missing file path."""
        import shutil
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()
        tmpdir, uploads = self._make_uploads_dir()
        try:
            with patch("ouroboros.tools.vision._allowed_file_roots", return_value=[uploads]):
                result = _vlm_query(ctx, prompt="Describe this.", file_path=str(uploads / "missing.png"))
            self.assertIn("⚠️", result)
            self.assertIn("not found", result.lower())
        finally:
            shutil.rmtree(tmpdir)

    def test_vlm_query_non_image_rejected(self):
        """vlm_query rejects non-image files (fail-closed MIME)."""
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()
        tmpdir, uploads = self._make_uploads_dir()
        txt_path = uploads / "notes.txt"
        txt_path.write_bytes(b"this is plain text, not an image")

        try:
            with patch("ouroboros.tools.vision._allowed_file_roots", return_value=[uploads]):
                result = _vlm_query(ctx, prompt="What is this?", file_path=str(txt_path))
            self.assertIn("⚠️", result)
            self.assertIn("supported image", result.lower())
        finally:
            import shutil
            shutil.rmtree(tmpdir)

    def test_vlm_query_path_outside_uploads_rejected(self):
        """vlm_query rejects paths outside the allowed uploads directory."""
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()
        tmpdir, uploads = self._make_uploads_dir()
        # Create a PNG outside the uploads dir
        outside_path = pathlib.Path(tmpdir) / "secret.png"
        outside_path.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\x00' * 50)

        try:
            with patch("ouroboros.tools.vision._allowed_file_roots", return_value=[uploads]), self._jail(uploads):
                result = _vlm_query(ctx, prompt="What is this?", file_path=str(outside_path))
            self.assertIn("⚠️", result)
            self.assertIn("uploads directory", result)
        finally:
            import shutil
            shutil.rmtree(tmpdir)

    def test_vlm_query_configured_data_dir_isolation(self):
        """Without a task context, image roots use config's resolved installation root."""
        import shutil
        import os as os_mod
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()
        # Configure a custom data dir
        tmpdir, custom_uploads = self._make_uploads_dir()
        # The "default" home uploads path is different
        pathlib.Path("~/Ouroboros/data/uploads").expanduser().resolve()

        # Create a valid PNG in home_uploads area (mocked via a separate temp dir)
        home_tmp, _ = self._make_uploads_dir()
        home_uploads_mock = pathlib.Path(home_tmp) / "uploads"
        home_uploads_mock.mkdir(exist_ok=True)
        img_path = home_uploads_mock / "test.png"
        png_bytes = b'\x89PNG\r\n\x1a\n' + b'\x00' * 50
        img_path.write_bytes(png_bytes)

        try:
            # config resolves the installation environment once; the image reader
            # must use that owner rather than reconstructing another home root.
            with patch.dict(os_mod.environ, {"OUROBOROS_DATA_DIR": str(pathlib.Path(tmpdir))}), \
                    patch("ouroboros.config.DATA_DIR", pathlib.Path(tmpdir)):
                # We call the real _allowed_file_roots (not patched) here
                from ouroboros.tools.vision import _allowed_file_roots
                roots = _allowed_file_roots()
                # Two configured roots: the custom uploads AND the skill-state
                # tree (state/skills), where reviewed skills write screenshots.
                self.assertEqual(len(roots), 2)
                self.assertEqual(roots[0], pathlib.Path(tmpdir).resolve() / "uploads")
                self.assertEqual(roots[1], pathlib.Path(tmpdir).resolve() / "state" / "skills")
                # Attempt to read image from home_uploads_mock — should be rejected
                with patch("ouroboros.tools.vision._allowed_file_roots", return_value=roots), self._jail(tmpdir):
                    result = _vlm_query(ctx, prompt="test", file_path=str(img_path))
            self.assertIn("⚠️", result)
            self.assertIn("uploads directory", result)
        finally:
            shutil.rmtree(tmpdir)
            shutil.rmtree(home_tmp)

    def test_vlm_query_symlink_escape_rejected(self):
        """vlm_query rejects a symlink inside uploads that points outside uploads."""
        import shutil
        from ouroboros.tools.vision import _vlm_query

        ctx = self._make_ctx()
        tmpdir, uploads = self._make_uploads_dir()
        # Create a real PNG outside uploads
        outside = pathlib.Path(tmpdir) / "secret.png"
        outside.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\x00' * 50)
        # Create symlink inside uploads pointing to outside file
        symlink = uploads / "link.png"
        symlink.symlink_to(outside)

        try:
            with patch("ouroboros.tools.vision._allowed_file_roots", return_value=[uploads]), self._jail(uploads):
                result = _vlm_query(ctx, prompt="test", file_path=str(symlink))
            # The symlink resolves outside uploads/ so it must be rejected
            self.assertIn("⚠️", result)
            self.assertIn("uploads directory", result)
        finally:
            shutil.rmtree(tmpdir)

    def test_vlm_query_tool_registered(self):
        """vlm_query and analyze_screenshot tools are properly registered."""
        import pathlib
        from ouroboros.tools.registry import ToolRegistry

        registry = ToolRegistry(
            repo_dir=pathlib.Path("/tmp"),
            drive_root=pathlib.Path("/tmp"),
        )
        tools = registry.available_tools()
        self.assertIn("analyze_screenshot", tools, "analyze_screenshot must be registered")
        self.assertIn("vlm_query", tools, "vlm_query must be registered")


# --- Typed local-image failures at the registry boundary (P4 Work B) ---------
#
# The registry types a builtin's string result by its first-line
# ``⚠️ IDENTIFIER`` marker, so vision's identifier-less prose refusals
# ("⚠️ File not found: x.png") were recorded as status=ok in tools.jsonl, the
# outcome classifier and the acceptance packet. These exercise the PUBLIC tools
# through ``ToolRegistry.execute_result`` — the real boundary, not the handler.


def _real_png_bytes() -> bytes:
    """A genuinely decodable 1x1 RGBA PNG (zlib/struct, no PIL fixture files)."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"\x00" + bytes((255, 0, 0, 255)))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _vision_registry(tmp_path, monkeypatch):
    """A real ToolRegistry whose vision roots are one isolated uploads dir."""
    import ouroboros.safety as safety
    import ouroboros.tools.vision as vision
    from ouroboros.tools.registry import ToolRegistry

    uploads = tmp_path / "isolated_uploads"
    uploads.mkdir()
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.messages = []
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(vision, "_allowed_file_roots", lambda *_a, **_k: [uploads])
    return registry, uploads


def test_view_image_missing_file_is_a_typed_warning_at_the_registry(tmp_path, monkeypatch):
    """#1074: an admitted, absent image is a discovery miss, not a failed call."""
    registry, uploads = _vision_registry(tmp_path, monkeypatch)

    result = registry.execute_result("view_image", {"path": str(uploads / "missing.png")})

    assert (result.status, result.code) == ("ok", "LEGACY_WARNING")
    assert result.text.startswith("⚠️ FILE_NOT_FOUND: image file not found: ")
    assert registry._ctx.messages == []


def test_vlm_query_missing_file_is_typed_and_never_builds_a_client(tmp_path, monkeypatch):
    import ouroboros.tools.vision as vision

    registry, uploads = _vision_registry(tmp_path, monkeypatch)

    def _no_client():
        raise AssertionError("a refused local file must not construct a VLM client")

    monkeypatch.setattr(vision, "_get_llm_client", _no_client)

    result = registry.execute_result(
        "vlm_query", {"prompt": "what is this?", "file_path": str(uploads / "missing.png")},
    )

    assert (result.status, result.code) == ("ok", "LEGACY_WARNING")
    assert "not found" in result.text.lower()
    assert registry._ctx.messages == []


def test_view_image_success_stays_ok_and_attaches_the_image_block(tmp_path, monkeypatch):
    registry, uploads = _vision_registry(tmp_path, monkeypatch)
    img = uploads / "chart.png"
    img.write_bytes(_real_png_bytes())

    result = registry.execute_result("view_image", {"path": str(img)})

    assert (result.status, result.code) == ("ok", "OK"), result.text
    blocks = [
        block
        for message in registry._ctx.messages
        for block in (message.get("content") or [])
        if isinstance(block, dict) and block.get("type") == "image_url"
    ]
    assert len(blocks) == 1, registry._ctx.messages
    assert blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")
    source = pathlib.Path(blocks[0]["_source_path"])
    assert source.parent == tmp_path / "uploads" / "views", source
    assert source.exists()


def test_view_image_policy_denial_keeps_its_blocked_status(tmp_path, monkeypatch):
    import ouroboros.protected_artifacts as protected_artifacts

    registry, uploads = _vision_registry(tmp_path, monkeypatch)
    img = uploads / "protected.png"
    img.write_bytes(_real_png_bytes())
    monkeypatch.setattr(
        protected_artifacts,
        "block_reason_for_path",
        lambda *_a, **_k: "⚠️ RESOURCE_POLICY_BLOCKED: synthetic",
    )

    result = registry.execute_result("view_image", {"path": str(img)})

    # The policy owner already typed its own refusal; vision must not re-type it.
    assert result.status == "blocked", (result.status, result.code, result.text)
    assert "synthetic" in result.text
    assert registry._ctx.messages == []


def test_view_image_non_image_and_outside_root_are_argument_errors(tmp_path, monkeypatch):
    registry, uploads = _vision_registry(tmp_path, monkeypatch)
    notes = uploads / "notes.txt"
    notes.write_bytes(b"this is plain text, not an image")
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(_real_png_bytes())

    not_an_image = registry.execute_result("view_image", {"path": str(notes)})
    off_root = registry.execute_result("view_image", {"path": str(outside)})

    assert (not_an_image.status, not_an_image.code) == ("error", "TOOL_ARG_ERROR")
    assert "supported image" in not_an_image.text.lower()
    assert (off_root.status, off_root.code) == ("error", "TOOL_ARG_ERROR")
    assert registry._ctx.messages == []


def test_view_image_provider_payload_cap_keeps_vlm_error(tmp_path, monkeypatch):
    """The provider cap is a provider limit (like the base64 path), not a bad argument."""
    import ouroboros.tools.vision as vision

    registry, uploads = _vision_registry(tmp_path, monkeypatch)
    img = uploads / "huge.png"
    img.write_bytes(_real_png_bytes())

    def over_cap(_raw, _mime):
        raise vision._ProviderCapExceeded("⚠️ VLM_IMAGE_TOO_LARGE: image payload exceeds 6MB provider cap")

    monkeypatch.setattr(vision, "_image_payload_from_bytes", over_cap)
    result = registry.execute_result("view_image", {"path": str(img)})
    assert (result.status, result.code) == ("error", "VLM_ERROR")
    assert "VLM_IMAGE_TOO_LARGE" in result.text
    assert registry._ctx.messages == []


def test_vlm_query_provider_capability_gap_keeps_vlm_error(tmp_path, monkeypatch):
    import ouroboros.tools.vision as vision

    registry, uploads = _vision_registry(tmp_path, monkeypatch)
    img = uploads / "chart.png"
    img.write_bytes(_real_png_bytes())
    monkeypatch.setattr(vision, "_get_llm_client", lambda: object())
    monkeypatch.setattr(vision, "_resolve_vlm_model", lambda *_a, **_k: "")

    result = registry.execute_result(
        "vlm_query", {"prompt": "what is this?", "file_path": str(img)},
    )

    assert result.status == "error"
    assert result.code == "VLM_ERROR", result.text


def test_vlm_query_without_any_image_argument_is_typed(tmp_path, monkeypatch):
    registry, _uploads = _vision_registry(tmp_path, monkeypatch)

    result = registry.execute_result("vlm_query", {"prompt": "what is this?"})

    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")


def test_attach_outside_a_registry_call_publishes_nothing(tmp_path, monkeypatch):
    """The host's same-round auto-attach caller runs OUTSIDE any builtin
    invocation: no sidecar slot is installed and the ctx carries no sidecar
    attribute, so the loader's publish is a no-op and the (ok, message) contract
    is unchanged."""
    import ouroboros.tools.vision as vision

    uploads = tmp_path / "isolated_uploads"
    uploads.mkdir()
    monkeypatch.setattr(vision, "_allowed_file_roots", lambda *_a, **_k: [uploads])
    ctx = SimpleNamespace(messages=[], drive_root=str(tmp_path))

    ok, message = vision.attach_local_image_to_context(ctx, str(uploads / "missing.png"))

    assert ok is False
    assert "not found" in message.lower()
    assert not hasattr(ctx, "_active_builtin_tool_result")
    assert ctx.messages == []


if __name__ == "__main__":
    unittest.main()
