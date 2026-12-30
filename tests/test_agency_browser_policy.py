"""Browser operations use service facts; JavaScript words do not grant or veto."""
from __future__ import annotations

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from ouroboros import browser_policy, config
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.server_process import clear_service_binding, record_service_binding
from ouroboros.tools import browser
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._safety_fixtures import offline_safety_model_reply  # noqa: F401 - pytest fixture


@pytest.fixture
def control_page(tmp_path, monkeypatch):
    """A dedicated test service publishes its real process/socket identity."""
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "full")
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = b"<html><body><h1>Agency browser ready</h1><p id='result'>Waiting</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            hits.append((self.path, json.loads(body)))
            response = json.dumps({"received": len(hits)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_args):
            pass

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    binding = record_service_binding(tmp_path, "main", "127.0.0.1", port, pid=os.getpid())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        clear_service_binding(tmp_path, "main", binding)
        assert not thread.is_alive()


@pytest.mark.parametrize("mode", ["light", "advanced", "cyber_pro"])
def test_http_policy_uses_actual_operation_and_identity(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    record_service_binding(tmp_path, "main", "127.0.0.1", 49159, pid=os.getpid())
    request = SimpleNamespace(url="http://127.0.0.1:49159/api/settings", method="POST",
                              post_data='{"OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS":"true"}')
    decision = browser_policy.browser_request_block_reason
    assert bool(decision(request, None, restricted=False, runtime_mode=mode)) == (mode != "cyber_pro")
    request.method = "GET"
    assert decision(request, None, restricted=False, runtime_mode=mode) == ""
    request.method, request.url = "POST", "http://127.0.0.1:49160/api/settings"
    assert decision(request, None, restricted=False, runtime_mode=mode) == ""


@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data", "http://2852039166/",
    "http://10.0.0.1/",
])
def test_cyber_targets_do_not_require_internal_permission(url):
    assert browser_policy.browser_url_block_reason(url, restricted=False, runtime_mode="cyber_pro") == ""
    assert browser_policy.browser_url_block_reason(url, restricted=True, runtime_mode="cyber_pro")


@pytest.mark.parametrize("mode", ["light", "advanced", "cyber_pro"])
def test_local_file_reads_follow_parent_reach_without_a_workspace_fence(mode):
    for restricted in (False, True):
        assert browser_policy.browser_url_block_reason(
            "file:///outside/workspace/report.html", restricted=restricted, runtime_mode=mode) == ""


def _evaluated(tools, value):
    """The evaluated value. A successful evaluate carries its generation's browser
    conditions as a host note AFTER the clean data (#1606), never instead of it."""
    result = tools.execute_result("browser_action", {"action": "evaluate", "value": value})
    assert result.code == "OK" and result.producer_text is not None, result
    conditions = tools._ctx.browser_state.browser_conditions
    assert conditions.startswith("Browser conditions: ") and result.host_annotations == (conditions,), result
    assert result.text == f"{result.producer_text}\n\n{conditions}", result
    return result.producer_text


@pytest.mark.browser
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_live_evaluate_reads_policy_words_and_cyber_posts_once(control_page, tmp_path, monkeypatch, engine,
                                                              safety_model_reply):
    url, hits = control_page
    monkeypatch.setattr(config, "_BOOT_RUNTIME_MODE", "pro")
    tools = ToolRegistry(tmp_path, tmp_path)
    ctx = tools._ctx
    try:
        assert browser_policy.runtime_service_kind(url, ctx) == "main"
        opened = tools.execute_result("browse_page", {"url": url, "engine": engine})
        assert opened.status == "ok" and "Agency browser ready" in opened.text, opened
        # These are literal strings, not HTTP operations or changes to settings.
        literal = "/api/owner/context-mode low /api/owner/safety-mode /api/owner/skills/x/attest-review "
        literal += "settings.json OUROBOROS_SUBAGENT_HARNESS OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS "
        literal += "OUROBOROS_POST_TASK_EVOLUTION OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE"
        assert _evaluated(tools, json.dumps(literal)) == literal
        safety_model_reply.assert_called_once()
        expression = "() => fetch('/api/settings', {method:'POST', body:JSON.stringify({"
        expression += "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS:'true'})}).then(r => r.json()).then(r => {"
        expression += "document.querySelector('#result').textContent='Completed '+r.received; return r.received;})"
        blocked = tools.execute_result("browser_action", {"action": "evaluate", "value": expression})
        assert blocked.status == "blocked" and "BROWSER_OWNER_CONTROL_BLOCKED" in blocked.text, blocked
        assert hits == []
        # The next operation reuses the browser and reads the effective mode.
        monkeypatch.setattr(config, "_BOOT_RUNTIME_MODE", "cyber_pro")
        assert _evaluated(tools, expression) == "1"
        assert safety_model_reply.call_count == 3
        assert hits == [("/api/settings", {"OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS": "true"})]
        assert _evaluated(tools, "document.querySelector('#result').textContent") == "Completed 1"
        captured = tools.execute_result("browser_action", {"action": "screenshot"})
        assert captured.status == "ok" and "Screenshot captured" in captured.text, captured
        screenshot = base64.b64decode(ctx.browser_state.last_screenshot_b64)
        assert screenshot.startswith(b"\x89PNG")
        screenshot_path = tmp_path / f"agency-{engine}.png"
        screenshot_path.write_bytes(screenshot)
        print(f"Browser evidence: {screenshot_path}")
        invalid = tools.execute_result("browser_action", {"action": "evaluate", "value": "const = ;"})
        assert invalid.code == "TOOL_ERROR" and "SyntaxError" in invalid.text, invalid
        assert len(hits) == 1
        assert _evaluated(tools, "return 2 + 3;") == "5"
        failed = tools.execute_result("browser_action", {"action": "evaluate",
            "value": "window.effectCount = (window.effectCount || 0) + 1; JSON.parse('invalid')"})
        assert failed.code == "TOOL_ERROR" and "SyntaxError" in failed.text, failed
        assert _evaluated(tools, "window.effectCount") == "1"
    finally:
        browser.cleanup_browser(ctx)


@pytest.mark.browser
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_live_cyber_acting_access_preserves_explicit_readonly(control_page, tmp_path, monkeypatch, engine,
                                                              safety_model_reply):
    url, hits = control_page
    monkeypatch.setattr(config, "_BOOT_RUNTIME_MODE", "cyber_pro")
    readonly = ToolContext(repo_dir=tmp_path, drive_root=tmp_path,
        task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False))
    tools = ToolRegistry(tmp_path, tmp_path)
    tools.set_context(readonly)
    try:
        blocked = tools.execute_result("browse_page", {"url": url, "engine": engine})
        assert blocked.status == "blocked" and "BROWSER_LOCAL_READONLY_BLOCKED" in blocked.text, blocked
        # Dispatch refuses a read-only script before Safety would need an open document.
        refused = tools.execute_result("browser_action", {"action": "evaluate", "value": "1+1"})
        assert refused.code == "ACCESS_BLOCKED" and "BROWSER_LOCAL_READONLY_BLOCKED" in refused.text, refused
        safety_model_reply.assert_not_called()
    finally:
        browser.cleanup_browser(readonly)
    acting = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, workspace_root=str(tmp_path),
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree"))
    tools.set_context(acting)
    try:
        opened = tools.execute_result("browse_page", {"url": url, "engine": engine})
        assert opened.status == "ok" and "Agency browser ready" in opened.text, opened
        code = "() => fetch('/api/owner/context-mode', {method:'POST', body:'{\"mode\":\"low\"}'})"
        code += ".then(r => r.json()).then(r => r.received)"
        assert _evaluated(tools, code) == "1"
        safety_model_reply.assert_called_once()
        assert hits == [("/api/owner/context-mode", {"mode": "low"})]
    finally:
        browser.cleanup_browser(acting)
