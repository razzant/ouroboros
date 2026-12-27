#!/usr/bin/env python3
"""Thin CLI adapter used by harness-bench-fast ``run-cli``.

``harness_bench run-cli`` invokes the configured command with:

    cwd=<fresh task workspace>
    argv=[...configured command..., <official task prompt>]

This wrapper preserves that contract and delegates to ``ouroboros run`` with the
current working directory as the external workspace root, always at an explicit
server address: the one ``--url`` names, else a server this call starts and stops
itself. The wrapper writes per-task logs outside the transient benchmark workspace so they survive cleanup.
Downstream the prompt is handed to ``ouroboros run`` via ``--prompt-file`` (the
durable ``prompt.txt`` in the log dir), never as an argv tail (E2BIG hygiene).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any


DEFAULT_REPO = pathlib.Path(__file__).resolve().parents[3]
# Invoked as a SCRIPT by `harness_bench run-cli`, so the repo root is not implicitly on the
# path the way it is for the package-imported adapters.
if str(DEFAULT_REPO) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO))

from devtools.benchmarks.common.result_index import runtime_terminal_disclosure  # noqa: E402
from devtools.benchmarks.common.run_profile import task_receipt  # noqa: E402
from devtools.benchmarks.common.run_roots import caller_settings_path, run_root  # noqa: E402
from devtools.benchmarks.common.run_server import RunServer, refused_before_acceptance  # noqa: E402
from devtools.benchmarks.harness_bench_fast.run_server import compile_profile  # noqa: E402

TIMEOUT_EXIT = 124  # as ``timeout(1)`` exits
DEFAULT_OUROBOROS_BIN = DEFAULT_REPO.parent / ".venv" / "bin" / "ouroboros"


def _safe_slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "")).strip("-._")
    return text[:96] or "task"


def _task_id_from_workspace(workspace: pathlib.Path) -> str:
    name = workspace.name
    if name.startswith("hb_cli_"):
        stem = name.removeprefix("hb_cli_")
        parts = stem.split("_")
        if len(parts) > 1:
            return "_".join(parts[:-1]) or stem
    if name.startswith("hb_cli_prom_"):
        stem = name.removeprefix("hb_cli_prom_")
        parts = stem.split("_")
        if len(parts) > 1:
            return "_".join(parts[:-1]) or stem
    return name


def _read_json(path: pathlib.Path) -> Any:
    """Best-effort read; an absent/corrupt result file must not fail the wrapper."""
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - disclosure is best-effort, the run's exit code is not
        return None


def _write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _ensure_workspace_git_root(workspace: pathlib.Path) -> dict[str, Any]:
    """Make harness-bench's temp workspace acceptable as Ouroboros external workspace."""

    probe = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=workspace,
        text=True,
        capture_output=True,
    )
    if probe.returncode == 0 and pathlib.Path(probe.stdout.strip()).resolve(strict=False) == workspace:
        return {"created": False, "status": "already_git_root"}
    if probe.returncode == 0:
        return {"created": False, "status": "nested_git_root", "root": probe.stdout.strip()}

    init = subprocess.run(["git", "init"], cwd=workspace, text=True, capture_output=True)
    config_email = subprocess.run(
        ["git", "config", "user.email", "ouroboros-harness-bench@example.invalid"],
        cwd=workspace,
        text=True,
        capture_output=True,
    )
    config_name = subprocess.run(
        ["git", "config", "user.name", "Ouroboros Harness Bench"],
        cwd=workspace,
        text=True,
        capture_output=True,
    )
    return {
        "created": init.returncode == 0,
        "status": "initialized" if init.returncode == 0 else "init_failed",
        "init_returncode": init.returncode,
        "init_stderr": init.stderr[-500:],
        "config_email_returncode": config_email.returncode,
        "config_name_returncode": config_name.returncode,
    }


def _cli_prefix(named: str) -> list[str]:
    """The named client, else the workspace's installed one, else this interpreter's own module."""
    if named or DEFAULT_OUROBOROS_BIN.is_file():
        return [str(pathlib.Path(named or DEFAULT_OUROBOROS_BIN).expanduser())]
    return [sys.executable, "-m", "ouroboros.cli"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", default=str(DEFAULT_REPO))
    parser.add_argument("--url", default="", help="use this running server read-only; default: start one for this call")
    parser.add_argument("--data-dir", default="",
                        help="new or empty data root for the started server; with --url, the root that server must serve")
    parser.add_argument("--settings-path", default="")
    parser.add_argument("--ouroboros-bin", default=os.environ.get("OUROBOROS_BIN", ""))
    parser.add_argument("--model", required=True)
    parser.add_argument("--log-root", default="")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--memory-mode", default="empty", choices=["empty", "forked", "shared"])
    parser.add_argument("--no-start-server", action="store_true", help="never start a server; needs --url")
    parser.add_argument("--prompt-file", default="")
    parser.add_argument("prompt", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.no_start_server and not args.url:
        parser.error("--no-start-server needs --url: no default server address is assumed")

    prompt_parts = list(args.prompt or [])
    if prompt_parts and prompt_parts[0] == "--":
        prompt_parts = prompt_parts[1:]
    prompt = " ".join(prompt_parts).strip()
    if args.prompt_file:
        prompt = pathlib.Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt:
        print("harness-bench-fast wrapper: missing prompt", file=sys.stderr)
        return 2

    workspace = pathlib.Path.cwd().resolve(strict=False)
    repo_dir = pathlib.Path(args.repo_dir).expanduser().resolve(strict=False)
    data_dir = pathlib.Path(args.data_dir).expanduser().resolve(strict=False) if args.data_dir else None
    settings_path = caller_settings_path(args.settings_path)
    log_root = (pathlib.Path(args.log_root).expanduser().resolve(strict=False) if args.log_root
                else run_root("harness_bench_fast"))
    task_id = _task_id_from_workspace(workspace)
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"{_safe_slug(task_id)}_", dir=log_root))
    record: dict[str, Any] = {}
    profile: dict[str, Any] | None = None
    server = RunServer(model=args.model, settings_path=settings_path, named=bool(args.settings_path),
                       url=args.url, data_root=data_dir, record=record)
    try:
        if server.attached:
            server.attach()
        else:
            profile = compile_profile(args.model, settings_path, named=bool(args.settings_path))
            server.start(profile, repo_dir=repo_dir, parent=log_dir)
        returncode, summary = _run_task(args, server, prompt=prompt, workspace=workspace, repo_dir=repo_dir, log_dir=log_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"harness-bench-fast wrapper: {exc}", file=sys.stderr)
        returncode, summary = 1, {"returncode": 1, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        server.finish()
    actor = profile["actor"] if profile else {}
    _write_json(
        log_dir / "summary.json",
        {
            "schema": "ouroboros.harness_bench_fast.wrapper.v1",
            "task_id_guess": task_id,
            "workspace": str(workspace),
            "repo_dir": str(repo_dir),
            "data_dir": str(server.data_root or ""),
            "settings_path": str(settings_path) if args.settings_path else "",
            "model": server.model,  # as the server that ran the task spells it
            # A server named by --url keeps its own settings: they are reported as it serves them.
            "model_slots": actor.get("model_slots", {}),
            "available_subagents": actor.get("available_subagents", {}),
            "fixed_model_actor": actor,
            "profile_evidence": "server_observation" if "server_observation" in record else "not_observed",
            "server_started_by": "named_by_url" if server.attached else "this_call",
            **record,
            "memory_mode": args.memory_mode,
            **summary,
        },
    )
    return returncode


def _run_task(args: argparse.Namespace, server: RunServer, *, prompt: str, workspace: pathlib.Path,
              repo_dir: pathlib.Path, log_dir: pathlib.Path) -> tuple[int, dict[str, Any]]:
    """One prompt through the CLI, addressed to this server alone; its exit code and what the task recorded."""
    git_workspace = _ensure_workspace_git_root(workspace)
    log_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = log_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    result_json = log_dir / "ouroboros-task-result.json"
    started = time.time()
    env = server.cli_env(repo_dir)
    cmd = [
        *_cli_prefix(args.ouroboros_bin),
        "--url",
        server.base_url,
        "run",
        "--workspace",
        str(workspace),
        "--memory-mode",
        args.memory_mode,
        "--quiet",
        "--timeout",
        str(max(0, int(args.timeout))),
        "--result-json-out",
        str(result_json),
        "--actor-id",
        "harness-bench-fast",
    ]
    # E2BIG hygiene (C5): the prompt already lives on disk above; it travels to
    # `ouroboros run` as a file, never as an argv tail.
    cmd.extend(["--prompt-file", str(prompt_path)])

    timed_out = False

    def _run_once() -> subprocess.CompletedProcess[str]:
        nonlocal timed_out
        try:
            return subprocess.run(
                cmd,
                cwd=str(repo_dir),
                env=env,
                text=True,
                capture_output=True,
                timeout=max(1, int(args.timeout)) + 90,
            )
        except subprocess.TimeoutExpired as exc:  # its output so far arrives as bytes even in text mode
            timed_out = True
            stdout, stderr = (part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part or ""
                              for part in (exc.stdout, exc.stderr))
            return subprocess.CompletedProcess(cmd, TIMEOUT_EXIT, stdout, stderr)

    # The server can return HTTP 503 "supervisor is still starting" on a
    # cold start (or mid-run supervisor restart). That is an infra startup race,
    # not the task's own time budget, so retry a few times instead of scoring
    # the task as an instant failure. Any other failure may follow a task the server took.
    completed = _run_once()
    startup_retries = 0
    if completed.returncode:
        while startup_retries < 18 and refused_before_acceptance(completed, result_json):
            time.sleep(10)
            startup_retries += 1
            completed = _run_once()

    (log_dir / "stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
    (log_dir / "stderr.txt").write_text(completed.stderr or "", encoding="utf-8")
    result = _read_json(result_json)
    return int(completed.returncode), {
        "workspace_git": git_workspace,
        "returncode": completed.returncode,
        "timed_out": timed_out,
        "startup_retries": startup_retries,
        "elapsed_sec": round(time.time() - started, 3),
        "stdout_chars": len(completed.stdout or ""),
        "stderr_chars": len(completed.stderr or ""),
        "result_json": str(result_json),
        # The runtime task result is written to `result_json` by `--result-json-out`, but
        # the summary only ever POINTED at it, so a task the runtime truncated (per-task
        # USD rail, round cap) was indistinguishable from an honest verifier failure in
        # every artefact a reader of this summary sees.
        "runtime_outcome": runtime_terminal_disclosure(result),
        "task_receipt": task_receipt(result, model=server.model),
    }


if __name__ == "__main__":
    raise SystemExit(main())
