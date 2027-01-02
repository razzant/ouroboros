"""Headless CLI surface: ouroboros run/watch/wait/patch and bench adapters.

The task/workspace halves of this suite were split verbatim into
``tests/test_headless_task_api.py``, ``tests/test_headless_task_events.py``,
``tests/test_headless_workspace_shell.py``,
``tests/test_headless_workspace_patch.py`` and
``tests/test_headless_task_artifacts.py``; what remains is the command-line
entry point itself plus the benchmark adapters that drive it.
"""
from __future__ import annotations

import io
import json
import importlib.util
import pathlib
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros.utils import utc_now_iso


from tests._headless_cli_shared import (  # noqa: F401  (autouse fixture applies on import)
    _managed_worker_pool_available,
)


def test_cli_patch_downloads_http_artifact():
    from ouroboros.cli import _patch_bytes_from_result

    class FakeClient:
        def __init__(self):
            self.paths = []

        def get_bytes(self, path):
            self.paths.append(path)
            return b"diff --git a/a b/a\n"

    client = FakeClient()
    result = {"artifact_status": "ready", "artifacts": [{"kind": "workspace_patch", "name": "workspace.patch"}]}

    assert _patch_bytes_from_result(client, "task-1", result, strict=True).startswith(b"diff --git")
    assert client.paths == ["/api/tasks/task-1/artifacts/workspace.patch"]


def test_cli_patch_falls_back_to_workspace_patch_name():
    from ouroboros.cli import _patch_bytes_from_result

    class FakeClient:
        def __init__(self):
            self.paths = []

        def get_bytes(self, path):
            self.paths.append(path)
            return b"diff --git a/a b/a\n"

    client = FakeClient()
    result = {"artifact_status": "ready", "artifacts": [{"kind": "task_artifact", "name": "workspace.patch"}]}

    assert _patch_bytes_from_result(client, "task-1", result, strict=True).startswith(b"diff --git")
    assert client.paths == ["/api/tasks/task-1/artifacts/workspace.patch"]


def test_cli_patch_strict_rejects_empty_artifact():
    from ouroboros.cli import PatchCLIError, _patch_bytes_from_result

    class FakeClient:
        def get_bytes(self, path):
            return b""

    result = {"artifact_status": "ready", "artifacts": [{"kind": "workspace_patch", "name": "workspace.patch"}]}
    with pytest.raises(PatchCLIError, match="empty"):
        _patch_bytes_from_result(FakeClient(), "task-1", result, strict=True)


def test_cli_terminal_success_uses_outcome_axes():
    from ouroboros.cli import _is_terminal_success

    base = {
        "status": "completed",
        "artifact_status": "ready",
        "outcome_axes": {
            "execution": {"status": "ok"},
            "objective": {"status": "not_evaluated"},
        },
    }
    assert _is_terminal_success(base) is True

    failed_objective = {
        **base,
        "outcome_axes": {
            "execution": {"status": "ok"},
            "objective": {"status": "fail", "source": "task_acceptance_review"},
        },
    }
    assert _is_terminal_success(failed_objective) is False

    degraded_execution = {
        **base,
        "outcome_axes": {
            "execution": {"status": "degraded"},
            "objective": {"status": "not_evaluated"},
        },
    }
    assert _is_terminal_success(degraded_execution) is False

    # Pin the documented best_effort contract: a forced-finalization best-effort
    # completion is NOT clean terminal success (CLI strict modes must not treat
    # it as a clean pass)...
    best_effort_execution = {
        **base,
        "outcome_axes": {
            "execution": {"status": "best_effort"},
            "objective": {"status": "not_evaluated"},
        },
    }
    assert _is_terminal_success(best_effort_execution) is False


def test_cli_has_no_file_or_review_commit_groups():
    from ouroboros.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["run", "hello"]).command == "run"
    with pytest.raises(SystemExit):
        parser.parse_args(["files"])
    with pytest.raises(SystemExit):
        parser.parse_args(["commit"])
    with pytest.raises(SystemExit):
        parser.parse_args(["review"])
    with pytest.raises(SystemExit):
        parser.parse_args(["skills", "review", "demo"])


def test_source_server_start_is_blocked_in_packaged_cli_env(monkeypatch):
    from ouroboros import cli

    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("direct server start"))

    with pytest.raises(cli.CLIError, match="packaged CLI must launch the desktop app"):
        cli._start_local_server("http://127.0.0.1:8765")


def test_the_apps_command_finds_start_after_any_option_that_takes_a_value():
    """Only the outer command can open the app, so it must see `--start` wherever the inner parser would."""
    from ouroboros.cli import build_parser
    from ouroboros.packaged_cli import _run_start_index

    run = build_parser()._subparsers._group_actions[0].choices["run"]
    taking_a_value = [name for action in run._actions if action.nargs is None for name in action.option_strings]
    assert {"--timeout", "--prompt-file", "--patch-out", "--result-json-out"} <= set(taking_a_value)
    for option in taking_a_value:
        assert _run_start_index(["run", option, "5", "--start", "hello"], 0) == 3, option
    for flag in (name for action in run._actions if action.nargs == 0 for name in action.option_strings if name != "--start"):
        assert _run_start_index(["run", flag, "--start", "hello"], 0) == 2, flag
    assert _run_start_index(["run", "--title", "--start", "hello"], 0) is None  # the word after --title is its value
    assert _run_start_index(["run", "tell me about", "--start"], 0) is None  # and here it is part of the prompt


def test_cli_run_no_stream_waits_without_jsonl(monkeypatch, capsys):
    from ouroboros import cli

    class FakeClient:
        def request(self, method, path, body=None):
            assert method == "POST"
            assert path == "/api/tasks"
            return {"task_id": "abc123"}

    monkeypatch.setattr(cli, "_client", lambda args, start=False: FakeClient())
    monkeypatch.setattr(cli, "_wait_task", lambda client, task_id, timeout_sec: {"status": "completed", "result": "done"})

    assert cli.main(["run", "--no-stream", "hello"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "done"


def test_cli_exports_task_result_posix_names_in_json_and_jsonl(tmp_path, monkeypatch, capsysbinary):
    from ouroboros import cli

    artifacts = [{"name": name} for name in ("report-\udcff.txt", r"report-\udcff.txt", "файл🪶.txt")]
    result = {"status": "completed", "result": "готово", "artifacts": artifacts}
    event = {"type": "task_result", "data": result, "cursor": {"v": 2}}

    class Client:
        def request(self, method, path, body=None):
            if (method, path) == ("POST", "/api/tasks"):
                return {"task_id": "done"}
            assert (method, path) == ("GET", "/api/tasks/done")
            return result

        def stream_sse(self, path, *, timeout, body):
            assert path == "/api/tasks/done/events"
            yield event

    monkeypatch.setattr(cli, "_client", lambda *args, **kwargs: Client())
    output = tmp_path / "result.json"
    assert cli.main(["run", "--jsonl", "--result-json-out", str(output), "hello"]) == 0
    lines = capsysbinary.readouterr().out.decode("utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [event, {"type": "final", "task_id": "done", "result": result}]
    assert cli.main(["tasks", "show", "done"]) == 0
    show = capsysbinary.readouterr().out.decode("utf-8")
    saved = output.read_bytes().decode("utf-8")
    assert json.loads(saved) == json.loads(show) == result
    for wire in [*lines, saved, show]:
        assert r'"report-\udcff.txt"' in wire and r'"report-\\udcff.txt"' in wire and "файл🪶.txt" in wire


@pytest.mark.parametrize("jsonl", [False, True])
@pytest.mark.parametrize("failing", ["no_changes", "download", "patch_folder", "result_folder"])
def test_a_run_delivery_that_fails_is_named_and_hides_no_other(tmp_path, monkeypatch, capsys, jsonl, failing):
    import http.client

    from ouroboros import cli

    status = "ready_no_changes" if failing == "no_changes" else "ready"
    result = {"status": "completed", "result": "the answer", "artifact_status": status,
              "artifacts": [{"kind": "workspace_patch", "name": "workspace.patch"}]}

    class Body(io.BytesIO):
        def read(self, *args):
            if failing == "download":
                raise http.client.IncompleteRead(b"diff", 900)
            return super().read(*args)

    client = cli.OuroborosHTTPClient("http://127.0.0.1:1")
    monkeypatch.setattr(client, "request", lambda method, *_a, **_kw: {"task_id": "done"} if method == "POST" else result)
    monkeypatch.setattr(cli, "open_url", lambda *_a, **_kw: Body(b"diff --git a/a b/a\n"))
    monkeypatch.setattr(cli, "_client", lambda *args, **kwargs: client)
    absent = tmp_path / "ab\\sent"  # a backslash on every system: the path is told as it is, ready to copy
    patch = (absent if failing == "patch_folder" else tmp_path) / "result.patch"
    saved = (absent if failing == "result_folder" else tmp_path) / "result.json"
    flags = ["--jsonl"] if jsonl else []
    assert cli.main(["run", "--no-stream", *flags, "--patch-out", str(patch), "--result-json-out", str(saved), "hello"]) == 1
    said = capsys.readouterr()
    answer = json.loads(said.out.splitlines()[-1])["result"]["result"] if jsonl else said.out.strip()
    assert answer == "the answer"
    assert saved.exists() is (failing != "result_folder") and patch.exists() is (failing == "result_folder")
    problems = [line for line in said.err.splitlines() if line.startswith("error: ")]
    assert len(problems) == 1 and "task done" in problems[0]
    assert {"no_changes": "no changes", "download": "broke off", "patch_folder": str(patch),
            "result_folder": str(saved)}[failing] in problems[0]


@pytest.mark.parametrize("command", ["tail", "follow"])
def test_cli_logs_output_keeps_posix_names_and_literal_spelling_distinct(command, monkeypatch, capsysbinary):
    from ouroboros import cli

    entries = [{"type": "task_done", "ts": "same", "artifact_bundle": {"artifacts": [{"name": name}]}}
               for name in ("report-\udcff.txt", r"report-\udcff.txt")]
    client = SimpleNamespace(request=lambda *_args: {"entries": entries})
    monkeypatch.setattr(cli, "_client", lambda *_args: client)
    if command == "tail":
        assert cli.main(["logs", command, "events"]) == 0
    else:
        def stop_after_one_page(_seconds):
            raise KeyboardInterrupt

        monkeypatch.setattr(cli.time, "sleep", stop_after_one_page)
        assert cli.main(["logs", command, "events"]) == 130  # Ctrl+C ends a follower without a traceback
    lines = capsysbinary.readouterr().out.decode("utf-8").splitlines()
    assert [json.loads(line) for line in lines] == entries


def test_cli_run_timeout_waits_through_finalization_grace(monkeypatch):
    from ouroboros import cli
    from supervisor import queue

    captured = {}

    class FakeClient:
        def request(self, method, path, body=None):
            return {"task_id": "abc123"}

    def fake_wait(_client, _task_id, timeout_sec):
        captured["timeout_sec"] = timeout_sec
        return {"status": "completed", "result": "done"}

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "2")
    queue.init(pathlib.Path("/tmp/ouroboros-test-data"))
    assert queue.FINALIZATION_GRACE_SEC == 2
    monkeypatch.setattr(cli, "_client", lambda args, start=False: FakeClient())
    monkeypatch.setattr(cli, "_wait_task", fake_wait)

    assert cli.main(["run", "--no-stream", "--timeout", "7", "hello"]) == 0
    assert captured["timeout_sec"] == 14.0
    monkeypatch.delenv("OUROBOROS_FINALIZATION_GRACE_SEC", raising=False)
    assert cli._deadline_wait_timeout(7) == 132.0


def test_cli_run_detach_prints_task_id_without_waiting(monkeypatch, capsys):
    from ouroboros import cli

    class FakeClient:
        def request(self, method, path, body=None):
            assert method == "POST"
            assert path == "/api/tasks"
            return {"task_id": "abc123"}

    monkeypatch.setattr(cli, "_client", lambda args, start=False: FakeClient())
    monkeypatch.setattr(cli, "_watch_task", lambda *args, **kwargs: pytest.fail("detach should not watch"))
    monkeypatch.setattr(cli, "_wait_task", lambda *args, **kwargs: pytest.fail("detach should not wait"))

    assert cli.main(["run", "--detach", "hello"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "abc123"


def test_cli_run_actor_id_is_sent_as_gateway_root_field(monkeypatch, capsys):
    from ouroboros import cli

    captured = {}

    class FakeClient:
        def request(self, method, path, body=None):
            captured["method"] = method
            captured["path"] = path
            captured["body"] = body
            return {"task_id": "abc123"}

    monkeypatch.setattr(cli, "_client", lambda args, start=False: FakeClient())
    monkeypatch.setattr(cli, "_watch_task", lambda *args, **kwargs: pytest.fail("detach should not watch"))

    assert cli.main(["run", "--detach", "--timeout", "7", "--actor-id", "operator-1", "hello"]) == 0
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/tasks"
    assert captured["body"]["description"] == "hello"
    assert "text" not in captured["body"]
    assert "prompt" not in captured["body"]
    assert captured["body"]["actor_id"] == "operator-1"
    assert captured["body"]["timeout_sec"] == 7.0
    assert captured["body"]["source"] == "cli"
    assert captured["body"]["metadata"]["source"] == "cli"
    assert "actor_id" not in captured["body"]["metadata"]
    assert capsys.readouterr().out.strip() == "abc123"


def test_cli_run_disable_tools_sent_as_gateway_root_field(monkeypatch, capsys):
    from ouroboros import cli

    captured = {}

    class FakeClient:
        def request(self, method, path, body=None):
            captured["method"] = method
            captured["path"] = path
            captured["body"] = body
            return {"task_id": "abc123"}

    monkeypatch.setattr(cli, "_client", lambda args, start=False: FakeClient())
    monkeypatch.setattr(cli, "_watch_task", lambda *args, **kwargs: pytest.fail("detach should not watch"))

    assert cli.main([
        "run", "--detach",
        "--disable-tools", "web_search,browse_page",
        "--disable-tools", "claude_code_edit",
        "hello",
    ]) == 0
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/tasks"
    assert captured["body"]["disabled_tools"] == ["web_search", "browse_page", "claude_code_edit"]
    assert capsys.readouterr().out.strip() == "abc123"


def test_cli_run_task_metadata_json_merges_but_cannot_forge_service_keys(monkeypatch, capsys):
    """--task-metadata-json (v6.56.0) merges user metadata (e.g. budget_profile)
    into body.metadata, but the host-owned delegation_role/source keys are spread
    last and can never be overridden by the user JSON (subagent forgery)."""
    from ouroboros import cli

    captured = {}

    class FakeClient:
        def request(self, method, path, body=None):
            captured["body"] = body
            return {"task_id": "abc123"}

    monkeypatch.setattr(cli, "_client", lambda args, start=False: FakeClient())
    monkeypatch.setattr(cli, "_watch_task", lambda *args, **kwargs: pytest.fail("detach should not watch"))

    payload = (
        '{"budget_profile": {"improvement_policy": "adaptive", "cost_hard_stop_pct": 0},'
        ' "delegation_role": "subagent", "source": "forged"}'
    )
    assert cli.main(["run", "--detach", "--task-metadata-json", payload, "hello"]) == 0
    metadata = captured["body"]["metadata"]
    assert metadata["budget_profile"] == {
        "improvement_policy": "adaptive",
        "cost_hard_stop_pct": 0,
    }
    assert metadata["delegation_role"] == "root"
    assert metadata["source"] == "cli"
    assert capsys.readouterr().out.strip() == "abc123"


def test_cli_run_task_metadata_json_rejects_invalid_payloads(monkeypatch):
    from ouroboros import cli

    monkeypatch.setattr(cli, "_client", lambda *args, **kwargs: pytest.fail("client should not be created"))

    for bad in ("not json", "[1, 2]"):
        args = SimpleNamespace(
            prompt=["hello"], delegation_role="root", task_metadata_json=bad,
        )
        with pytest.raises(cli.CLIError, match="task-metadata-json"):
            cli._run_command(args)


def test_cli_run_rejects_forged_subagent_role_before_request(monkeypatch):
    from ouroboros import cli

    monkeypatch.setattr(cli, "_client", lambda *args, **kwargs: pytest.fail("client should not be created"))

    args = SimpleNamespace(prompt=["hello"], delegation_role="subagent")
    with pytest.raises(cli.CLIError, match="internal schedule_subagent"):
        cli._run_command(args)


def test_cli_watch_caps_sse_wait_by_timeout(monkeypatch):
    from ouroboros import cli

    calls = []
    times = iter([100.0, 100.1, 100.2, 101.0])

    class FakeClient:
        def stream_sse(self, path, timeout=120.0, *, body=None):
            calls.append((path, timeout, body))
            return iter(())

    monkeypatch.setattr(cli.time, "time", lambda: next(times))
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)

    with pytest.raises(cli.TaskTimeoutCLIError):
        cli._watch_task(FakeClient(), "abc123", jsonl=False, quiet=True, timeout_sec=0.5)
    assert calls[0][2]["wait"] == 1  # fractional time still follows; zero would take a snapshot
    assert calls[0][1] <= 1.5


def test_cli_wait_task_caps_poll_request_by_timeout(monkeypatch):
    from ouroboros import cli

    calls = []
    times = iter([100.0, 100.1, 100.6])

    class FakeClient:
        timeout = 30.0

        def request(self, method, path, body=None, *, timeout=None):
            calls.append(timeout)
            raise cli.ConnectionCLIError("poll timed out")

    monkeypatch.setattr(cli.time, "time", lambda: next(times))

    with pytest.raises(cli.TaskTimeoutCLIError):
        cli._wait_task(FakeClient(), "abc123", timeout_sec=0.5)
    assert calls and calls[0] <= 0.5


def test_swebench_helper_records_cli_timeout_with_continue(tmp_path, monkeypatch):
    script_path = (
        pathlib.Path(__file__).resolve().parent.parent
        / "devtools"
        / "benchmarks"
        / "swe_bench"
        / "swebench_predictions.py"
    )
    spec = importlib.util.spec_from_file_location("swebench_predictions_test", script_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    rows_path = tmp_path / "rows.jsonl"
    output_path = tmp_path / "predictions.jsonl"
    logs_dir = tmp_path / "logs"
    rows_path.write_text(
        json.dumps({"instance_id": "inst1", "workspace_root": str(workspace), "problem_statement": "fix"}) + "\n",
        encoding="utf-8",
    )

    run_timeouts = []

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="abc\n", stderr="")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        run_timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 1), output="partial-out", stderr="partial-err")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "get_finalization_grace_sec", lambda: 7)
    # The server's own checks have their tests in test_swe_bench_run_server.py; nothing listens here.
    monkeypatch.setattr(module.PredictionServer, "ensure", lambda self: self.base_url)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "swebench_predictions.py",
            "--url",
            "http://127.0.0.1:9",
            # --allow-dirty-seed: this test exercises the CLI-timeout ledger path, not the
            # v6.75.0 seed-provenance gate, so it must not depend on the developer's tree state.
            "--allow-dirty-seed",
            "--input",
            str(rows_path),
            "--output",
            str(output_path),
            "--timeout",
            "1",
            "--continue-on-error",
            "--logs-dir",
            str(logs_dir),
        ],
    )

    assert module.main() == 0
    errors = (tmp_path / "predictions.jsonl.errors.jsonl").read_text(encoding="utf-8")
    assert '"timeout": true' in errors
    assert run_timeouts == [68]
    assert (logs_dir / "inst1" / "ouroboros.stdout").read_text(encoding="utf-8") == "partial-out"
    assert (logs_dir / "inst1" / "ouroboros.stderr").read_text(encoding="utf-8") == "partial-err"


def test_swebench_helper_takes_a_patch_in_any_encoding(tmp_path, monkeypatch):
    """``run --patch`` prints a patch as it is, and the files of a repository may be in any encoding: read as strict
    UTF-8, the first other byte ended the whole paid run, with every instance after it."""
    from devtools.benchmarks.swe_bench import swebench_predictions as helper

    workspace, rows, command, output = (tmp_path / name for name in ("workspace", "rows.jsonl", "command.py", "predictions.jsonl"))
    workspace.mkdir()
    rows.write_text(json.dumps({"instance_id": "inst1", "workspace_root": str(workspace), "problem_statement": "fix"}) + "\n", encoding="utf-8")
    command.write_text(
        r'import pathlib, sys; data = b"diff --git a/a b/a\n+caf\xe9\n"; sys.stdout.buffer.write(data); '
        r'pathlib.Path(sys.argv[sys.argv.index("--patch-out") + 1]).write_bytes(data)', encoding="utf-8")
    monkeypatch.setattr(helper.PredictionServer, "ensure", lambda self: "http://127.0.0.1:9")
    run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: run(cmd, **kwargs) if cmd[0] != "git" else
                        subprocess.CompletedProcess(cmd, 0, stdout="abc\n" if cmd[1] == "rev-parse" else "", stderr=""))
    monkeypatch.setattr(sys, "argv", ["swebench_predictions.py", "--allow-dirty-seed", "--input", str(rows), "--output", str(output),
                                      "--cli", shlex.join([sys.executable, str(command)])])
    assert helper.main() == 0
    assert [json.loads(line)["model_patch"] for line in output.read_text(encoding="utf-8").splitlines()] == [
        "diff --git a/a b/a\n+caf\ufffd\n"]


def test_terminal_bench_harbor_adapter_imports_without_harbor():
    script_path = (
        pathlib.Path(__file__).resolve().parent.parent
        / "devtools"
        / "benchmarks"
        / "terminal_bench"
        / "harbor_installed_agent.py"
    )
    spec = importlib.util.spec_from_file_location("terminal_bench_harbor_adapter_test", script_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.OuroborosTerminalBenchAgent.name() == "Ouroboros Installed"
    from devtools.benchmarks.harbor_agent.source_copy import repo_root

    assert repo_root() == pathlib.Path(__file__).resolve().parent.parent


def test_queue_restore_accepts_headless_chat_zero(tmp_path, monkeypatch):
    import supervisor.queue as queue
    from tests._shared import write_queue_document

    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "QUEUE_SEQ_COUNTER_REF", {"value": 0})
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", tmp_path / "state" / "queue_snapshot.json")
    monkeypatch.setattr(queue, "append_jsonl", lambda *args, **kwargs: None)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    write_queue_document(queue.QUEUE_SNAPSHOT_PATH, {
        "ts": utc_now_iso(),
        "pending": [{"task": {"id": "headless1", "type": "task", "chat_id": 0, "text": "x"}}], "running": [],
    })

    assert queue.restore_pending_from_snapshot(max_age_sec=900) == 1
    assert queue.PENDING[0]["id"] == "headless1"


def test_cli_start_waits_while_the_server_lives_and_supports_old_health(monkeypatch, capsys):
    """The wait follows the started server's health, its exit or failed boot, without a timer."""
    from types import SimpleNamespace

    from ouroboros import cli

    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)
    answers = iter([cli.ConnectionCLIError("refused")] * 3
                   + [{"status": "ok", "boot": {"phase": "serving", "dialogue_ready": False}}] * 100
                   + [{"status": "ok", "boot": {"phase": "serving", "dialogue_ready": True}}])

    class FakeClient:
        base_url = "http://127.0.0.1:8765"

        def request(self, method, path, body=None):
            assert (method, path) == ("GET", "/api/health")
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

    alive = SimpleNamespace(poll=lambda: None, returncode=None)
    assert cli._wait_for_started_tasks(FakeClient(), alive) is not None
    capsys.readouterr()  # the boot step it named while it waited

    answers = iter([{"status": "ok"}])
    assert cli._wait_for_started_tasks(FakeClient(), alive) is not None, "an older core counts at its first answer"

    answers = iter([{"status": "ok", "boot": {"phase": "ready", "dialogue_ready": False}}])
    assert cli._wait_for_started_tasks(FakeClient(), alive) is not None, "legacy providerless boot returns at ready"
    assert "configure a model provider" in capsys.readouterr().err  # drained: the next case must say it itself

    # server.py's providerless recovery sets the readiness latch without starting the supervisor: the boot
    # is task-ready while its chat stays closed. The guidance stays visible and the client is still returned,
    # so the caller sends its one POST (which is what meets the gateway's worker-pool 503).
    answers = iter([{"boot": {"phase": "ready", "dialogue_ready": False, "tasks_ready": True}}])
    assert cli._wait_for_started_tasks(FakeClient(), alive) is not None, "providerless task readiness needs no chat"
    err = capsys.readouterr().err
    assert "configure a model provider" in err and "/api/health" in err

    # The latch can be set while the phase is still serving: the return stays immediate (no extra poll),
    # with the same guidance; a second request here would stop the iterator and fail loudly.
    answers = iter([{"boot": {"phase": "serving", "dialogue_ready": False, "tasks_ready": True}}])
    assert cli._wait_for_started_tasks(FakeClient(), alive) is not None, "a set latch returns before the phase flips"
    assert "configure a model provider" in capsys.readouterr().err

    answers = iter([{"boot": {"phase": "ready", "dialogue_ready": True, "tasks_ready": True}}])
    assert cli._wait_for_started_tasks(FakeClient(), alive) is not None, "an open chat needs no guidance"
    assert capsys.readouterr().err == ""

    answers = iter([{"boot": {"phase": "ready", "dialogue_ready": True, "tasks_ready": False}}])
    with pytest.raises(cli.CLIError, match="pooled tasks are unavailable"):
        cli._wait_for_started_tasks(FakeClient(), alive)

    answers = iter([{"boot": {"phase": "failed", "dialogue_ready": True, "tasks_ready": False, "error": "init failed"}}])
    with pytest.raises(cli.CLIError, match="server start failed.*init failed"):
        cli._wait_for_started_tasks(FakeClient(), alive)

    exits = iter([None, None, 3])
    dead_soon = SimpleNamespace(poll=lambda: next(exits), returncode=3)
    answers = iter([cli.ConnectionCLIError("refused")] * 5)
    with pytest.raises(cli.CLIError, match="exited with code 3"):
        cli._wait_for_started_tasks(FakeClient(), dead_soon)


def test_source_cli_start_posts_only_after_task_readiness(monkeypatch, capsys):
    from ouroboros import cli

    phases = iter([None, False, True])
    calls = []
    url = "http://127.0.0.1:8765"

    class FakeClient:
        def __init__(self, base_url):
            self.base_url = base_url

        def request(self, method, path, body=None):
            calls.append((method, path))
            if path == "/api/health":
                tasks_ready = next(phases)
                if tasks_ready is None:
                    raise cli.ConnectionCLIError("not listening")
                return {"boot": {"phase": "serving", "dialogue_ready": True, "tasks_ready": tasks_ready}}
            assert method == "POST" and path == "/api/tasks" and body["description"] == "hello"
            return {"task_id": "one"}

    monkeypatch.setattr(cli, "OuroborosHTTPClient", FakeClient)
    monkeypatch.setattr(cli, "_start_local_server", lambda _url: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    assert cli.main(["--url", url, "run", "--start", "--detach", "hello"]) == 0
    assert calls == [("GET", "/api/health")] * 3 + [("POST", "/api/tasks")]
    assert capsys.readouterr().out == "one\n"


def test_cli_start_names_a_running_step_wait_on_stderr(monkeypatch, capsys):
    """A running step's wait (health's ``BootStep.wait``: its closed code and the owner's step)
    reaches stderr, also when it appears after the phase line was already named; the phase alone
    would leave an owner-ended wait invisible to a source launch."""
    from types import SimpleNamespace

    from ouroboros import cli

    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)
    step = {"name": "startup:queue_restore", "state": "running"}
    newer = {**step, "wait": {"code": "newer", "step": "update_ouroboros"}}
    damaged = {**step, "wait": {"code": "damaged", "step": "restore_saved_queue"}}
    unreadable = {**step, "wait": {"code": "unreadable"}}
    unknown = {**step, "wait": {"code": "unrecognized", "step": "unrecognized"}}
    serving = {"phase": "serving", "dialogue_ready": True, "tasks_ready": False}
    steps = [step, newer, newer, damaged, unreadable, unknown]
    answers = iter([*({"boot": {**serving, "steps": [s]}} for s in steps),
                    {"boot": {"phase": "ready", "dialogue_ready": True, "tasks_ready": True}}])

    class FakeClient:
        base_url = "http://127.0.0.1:8765"

        def request(self, method, path, body=None):
            assert (method, path) == ("GET", "/api/health")
            return next(answers)

    alive = SimpleNamespace(poll=lambda: None, returncode=None)
    assert cli._wait_for_started_tasks(FakeClient(), alive) is not None
    named = [line for line in capsys.readouterr().err.splitlines() if line.startswith("server boot:")]
    assert len(named) == 4 and named[0] == "server boot: serving"
    assert "written by a newer version" in named[1] and "Update Ouroboros" in named[1]
    assert "saved task queue was damaged" in named[2] and "restore the task queue from a working backup" in named[2]
    assert named[3] == "server boot: serving (waiting for a startup step)"


@pytest.mark.parametrize("dialogue_ready", [False, True], ids=["providerless", "chat-open"])
def test_source_cli_start_keeps_the_provider_guidance_and_posts_once(monkeypatch, capsys, dialogue_ready):
    """The task-ready providerless boot keeps the conditional guidance on stderr and still sends exactly
    one task POST; with the chat open the same shape stays silent."""
    from ouroboros import cli

    calls = []
    url = "http://127.0.0.1:8765"

    class FakeClient:
        def __init__(self, base_url):
            self.base_url = base_url

        def request(self, method, path, body=None):
            calls.append((method, path))
            if path == "/api/health":
                if len(calls) == 1:
                    raise cli.ConnectionCLIError("not listening")
                return {"boot": {"phase": "ready", "dialogue_ready": dialogue_ready, "tasks_ready": True}}
            assert method == "POST" and path == "/api/tasks" and body["description"] == "hello"
            return {"task_id": "one"}

    monkeypatch.setattr(cli, "OuroborosHTTPClient", FakeClient)
    monkeypatch.setattr(cli, "_start_local_server", lambda _url: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    assert cli.main(["--url", url, "run", "--start", "--detach", "hello"]) == 0
    out, err = capsys.readouterr()
    assert out == "one\n"
    assert calls == [("GET", "/api/health"), ("GET", "/api/health"), ("POST", "/api/tasks")]
    assert ("configure a model provider" in err and "/api/health" in err) is (not dialogue_ready)


@pytest.mark.parametrize("dialogue_ready", [False, True], ids=["chat-closed", "chat-open"])
def test_source_cli_start_explains_ready_without_tasks(monkeypatch, capsys, dialogue_ready):
    from ouroboros import cli

    answers = iter([cli.ConnectionCLIError("not listening"), {
        "status": "ok", "boot": {"phase": "ready", "dialogue_ready": dialogue_ready, "tasks_ready": False},
    }])

    class FakeClient:
        def __init__(self, base_url):
            self.base_url = base_url

        def request(self, method, path, body=None):
            assert (method, path) == ("GET", "/api/health")
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(cli, "OuroborosHTTPClient", FakeClient)
    monkeypatch.setattr(cli, "_start_local_server", lambda _url: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: pytest.fail("terminal boot must not keep waiting"))
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    assert cli.main(["--url", "http://127.0.0.1:8765", "run", "--start", "--detach", "hello"]) == 2
    out, err = capsys.readouterr()
    assert not out
    assert "pooled tasks are unavailable" in err and "/api/health" in err
    assert ("configure a model provider if none is set up" in err) is (not dialogue_ready)
