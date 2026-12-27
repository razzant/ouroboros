"""Stdlib-only in-container task runner, summary capture, and capability seeder for Harbor trials.

Uploaded to ``/logs/agent/container_task_runner.py`` and invoked under ``python -I`` inside the task
container so ``harbor_installed_agent.py`` executes no inline heredoc template.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

SERVER_URL = "http://127.0.0.1:8765"
RUNNER_SCRIPT_PATH = "/logs/agent/container_task_runner.py"
instruction_path = pathlib.Path("/logs/agent/instruction.txt")
config_path = pathlib.Path("/logs/agent/runner-config.json")
run_log = pathlib.Path("/logs/agent/ouroboros-run.jsonl")
stderr_log = pathlib.Path("/logs/agent/ouroboros-run.stderr.log")
task_id_path = pathlib.Path("/logs/agent/ouroboros-current-task-id.txt")
task_result_path = pathlib.Path("/logs/agent/ouroboros-task-result.json")
run_summary_path = pathlib.Path("/logs/agent/ouroboros-run-summary.json")
server_pid_path = pathlib.Path("/logs/agent/ouroboros.pid")
runner_identity_path = pathlib.Path("/logs/agent/ouroboros-runner.pid")
runner_stop_path = pathlib.Path("/logs/agent/ouroboros-runner.stop")
starter_state_path = pathlib.Path("/logs/agent/ouroboros-data/state/skill_starter.json")
starter_report_path = pathlib.Path("/logs/agent/ouroboros-starter-skills.json")

FINAL_STATUSES = {"completed", "failed", "cancelled", "rejected_duplicate"}
POLL_INTERVAL_SEC = 2
POLL_REQUEST_TIMEOUT_SEC = 30
POLL_RETRY_MAX_SEC = 30


def api(method: str, path: str, body: Any = None, timeout: float = 30) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(SERVER_URL + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw) if raw.strip() else {}


def emit(event: dict[str, Any]) -> None:
    with run_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def server_alive() -> bool | None:
    """True/False when the server PID is known alive/gone; None when unknown (never treated as gone)."""
    try:
        pid = int(server_pid_path.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None
    proc = pathlib.Path("/proc")
    if (proc / "self" / "stat").exists():
        try:
            stat = (proc / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return False
        except OSError:
            return None
        fields = stat.rsplit(")", 1)[-1].split()
        return not (fields and fields[0] in ("Z", "X"))
    if os.name == "nt":
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def poll_error_is_transient(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    return isinstance(exc, (OSError, http.client.HTTPException, ValueError))


def poll_task(
    task_id: str,
    deadline: float | None = None,
    *,
    sleep: Any = time.sleep,
    clock: Any = time.time,
    request_timeout: float = POLL_REQUEST_TIMEOUT_SEC,
) -> tuple[dict[str, Any], str, str]:
    seen_events: set[tuple[str, str]] = set()
    failures = 0
    error = ""

    def left() -> float | None:
        return None if deadline is None else deadline - clock()

    while True:
        if runner_stop_path.exists():
            raise SystemExit(1)
        remaining = left()
        if remaining is not None and remaining <= 0:
            reason = "deadline_passed"
            break
        try:
            result = api(
                "GET",
                "/api/tasks/" + urllib.parse.quote(task_id),
                timeout=request_timeout if remaining is None else min(request_timeout, remaining),
            )
        except Exception as exc:
            if runner_stop_path.exists():
                raise SystemExit(1)
            if not poll_error_is_transient(exc):
                raise
            failures += 1
            error = (type(exc).__name__ + ": " + str(exc))[:300]
            alive = server_alive()
            remaining = left()
            if alive is False or (remaining is not None and remaining <= 0):
                reason = "server_exited" if alive is False else "deadline_passed"
                break
            delay = min(POLL_RETRY_MAX_SEC, POLL_INTERVAL_SEC * 2 ** min(failures - 1, 5))
            delay = delay if remaining is None else min(delay, remaining)
            emit({"type": "poll_retry", "task_id": task_id, "attempt": failures,
                  "error": error, "server_alive": alive, "retry_in_sec": delay})
            sleep(delay)
            continue
        if runner_stop_path.exists():
            raise SystemExit(1)
        if failures:
            emit({"type": "poll_recovered", "task_id": task_id, "attempts": failures})
            failures, error = 0, ""
        for event in result.get("events") or []:
            key = (str(event.get("type") or ""), str(event.get("ts") or event.get("seq") or ""))
            if key in seen_events:
                continue
            seen_events.add(key)
            emit({"type": "task_event", "task_id": task_id, "data": event})
        if str(result.get("status") or "") in FINAL_STATUSES:
            return result, "", ""
        remaining = left()
        if remaining is None or remaining > 0:
            sleep(POLL_INTERVAL_SEC if remaining is None else min(POLL_INTERVAL_SEC, remaining))
    emit({"type": "poll_gave_up", "task_id": task_id, "reason": reason, "attempts": failures, "error": error})
    return {}, reason, error


def _skill_is_ready(skill: str, ext: dict[str, Any]) -> bool:
    rows = ext.get("skills") or ext.get("extensions") or ext.get("items") or []
    live_tools = set((ext.get("live") or {}).get("tools") or [])
    row_ok = any(
        isinstance(it, dict) and str(it.get("name") or "") == skill and it.get("enabled")
        and (it.get("executable_review", True) if "executable_review" in it else it.get("executable", True))
        for it in rows
    )
    if not row_ok:
        return False
    if skill == "keenable":
        return (
            any(str(t).endswith("_keenable_search_web_pages") for t in live_tools)
            and any(str(t).endswith("_keenable_fetch_page_content") for t in live_tools)
        )
    return True


def wait_for_starter_skills(
    max_wait_sec: float,
    expected_skills: list[str] | None = None,
    *,
    sleep: Any = time.sleep,
    clock: Any = time.time,
) -> list[str]:
    """Wait briefly for starter skills and return any expected skills that failed to become executable."""
    expected = [s for s in (expected_skills or []) if s]
    if max_wait_sec <= 0 and not expected:
        return []
    end = clock() + max(0.0, max_wait_sec)
    while True:
        starter_done = False
        try:
            data = json.loads(starter_state_path.read_text(encoding="utf-8"))
            starter_done = isinstance(data, dict) and data.get("state") in ("done", "skipped", "error")
        except (OSError, ValueError):
            pass
        if not expected:
            if starter_done or clock() >= end:
                return []
        else:
            missing = []
            try:
                req_timeout = max(0.5, min(5.0, end - clock()))
                ext = api("GET", "/api/extensions", timeout=req_timeout)
                missing = [s for s in expected if not _skill_is_ready(s, ext if isinstance(ext, dict) else {})]
            except Exception:
                missing = list(expected)
            if not missing:
                return []
            if clock() >= end:
                return missing
        sleep(min(0.5, max(0.05, end - clock())))


def run_task(cfg: dict[str, Any] | None = None) -> int:
    cfg = cfg if cfg is not None else json.loads(config_path.read_text(encoding="utf-8"))
    proc_stat = pathlib.Path("/proc/self/stat")
    if proc_stat.is_file():
        birth = proc_stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[19]
        runner_identity_path.write_text(f"{os.getpid()} {birth}\n", encoding="utf-8")
    if runner_stop_path.exists():
        raise SystemExit(1)
    phase_started = time.time()
    expected_skills = list(cfg.get("expected_starter_skills") or [])
    missing_skills = wait_for_starter_skills(
        float(cfg.get("wait_starter_skills_sec") or 0.0),
        expected_skills,
    )
    post_starter_now = time.time()
    starter_elapsed = max(0.0, post_starter_now - phase_started)
    if expected_skills:
        try:
            starter_report_path.parent.mkdir(parents=True, exist_ok=True)
            starter_report_path.write_text(json.dumps({
                "expected": expected_skills,
                "missing": missing_skills,
                "ready": not missing_skills,
                "elapsed_sec": round(starter_elapsed, 3),
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    instruction = instruction_path.read_text(encoding="utf-8")
    task_body: dict[str, Any] = {
        "description": instruction,
        "workspace_root": cfg["workspace_dir"],
        "workspace_mode": "external",
        "memory_mode": "empty",
        "service_teardown": "keep",
        "actor_id": "harbor-terminal-bench",
        "source": "terminal-bench",
        "metadata": {"source": "terminal-bench", "delegation_role": "root"},
        "disabled_tools": list(cfg.get("disabled_tools") or []),
    }
    if cfg.get("disable_agent_web"):
        task_body["allowed_resources"] = {"web": False}
    raw_timeout = int(cfg.get("task_timeout") or 0)
    harbor_left = float(cfg.get("harbor_left") or 0.0)
    phase_end = cfg.get("harbor_phase_end_epoch")
    safety_sec = int(cfg.get("deadline_safety_sec") or 0)
    poll_grace = float(cfg.get("poll_grace_sec") or 60.0)
    if raw_timeout > 0:
        if isinstance(phase_end, (int, float)) and phase_end > 0 and safety_sec > 0:
            task_timeout = max(1, min(raw_timeout, int(float(phase_end) - post_starter_now - safety_sec)))
        else:
            task_timeout = max(1, raw_timeout - int(starter_elapsed))
        task_body["timeout_sec"] = task_timeout
    created = api("POST", "/api/tasks", task_body)
    task_id = str(created.get("task_id") or "").strip()
    if not task_id:
        stderr_log.write_text(f"task creation did not return task_id: {created!r}\n", encoding="utf-8")
        print(json.dumps({"return_code": 1, "elapsed_sec": round(time.time() - phase_started, 3), "status": "create_failed"}))
        return 1
    task_id_path.write_text(task_id, encoding="utf-8")
    emit({"type": "task_created", "task_id": task_id, "data": created})

    if raw_timeout > 0:
        poll_deadline = (float(phase_end) + poll_grace) if isinstance(phase_end, (int, float)) and phase_end > 0 else (phase_started + harbor_left + poll_grace)
    else:
        poll_deadline = None
    latest, gave_up, last_error = poll_task(task_id, poll_deadline)
    if gave_up:
        with stderr_log.open("a", encoding="utf-8") as handle:
            handle.write(f"task poll gave up ({gave_up}): {last_error}\n")
        print(json.dumps({"return_code": 1, "elapsed_sec": round(time.time() - phase_started, 3), "task_id": task_id,
                          "status": "poll_failed", "reason_code": gave_up, "error": last_error}, ensure_ascii=False))
        return 1
    task_result_path.write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
    emit({"type": "final", "task_id": task_id, "result": latest})

    status = str(latest.get("status") or "")
    reason_code = str(latest.get("reason_code") or "")
    axes = latest.get("outcome_axes") if isinstance(latest.get("outcome_axes"), dict) else {}
    execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
    infra_failed = (
        reason_code == "llm_api_error"
        or str(execution.get("status") or "") == "infra_failed"
        or str(execution.get("reason_code") or "") == "llm_api_error"
    )
    loop_outcome = latest.get("loop_outcome") if isinstance(latest.get("loop_outcome"), dict) else {}
    resource_limit = latest.get("resource_limit")
    if not isinstance(resource_limit, dict):
        resource_limit = loop_outcome.get("resource_limit")
    truncation_codes = set(cfg.get("truncation_reason_codes") or ())
    summary = {
        "return_code": 2 if infra_failed else 0,
        "task_status_code": 0 if status == "completed" else 1,
        "elapsed_sec": round(time.time() - phase_started, 3),
        "task_id": latest.get("task_id") or latest.get("id"),
        "status": status,
        "reason_code": reason_code,
        "infra_failed": infra_failed,
        "truncated": reason_code in truncation_codes,
        "resource_limit": resource_limit if isinstance(resource_limit, dict) else {},
        "degraded": bool(latest.get("degraded") or loop_outcome.get("degraded") or missing_skills),
        "degraded_reason": str(
            latest.get("degraded_reason")
            or loop_outcome.get("degraded_reason")
            or (f"starter_skills_unavailable:{','.join(missing_skills)}" if missing_skills else "")
        ),
        **({"missing_starter_skills": missing_skills} if missing_skills else {}),
        "cost_usd": latest.get("cost_usd"),
        "prompt_tokens": latest.get("prompt_tokens"),
        "completion_tokens": latest.get("completion_tokens"),
        "total_rounds": latest.get("total_rounds"),
    }
    run_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 2 if infra_failed else 0


def capture_task_summary(*, interrupted: bool, logs_dir: pathlib.Path | None = None,
                         proc_dir: pathlib.Path = pathlib.Path("/proc")) -> int:
    logs = logs_dir or run_log.parent
    if interrupted:
        (logs / "ouroboros-runner.stop").touch()
        try:
            pid_str, birth = (logs / "ouroboros-runner.pid").read_text(encoding="utf-8").split()
            pid = int(pid_str)
            if sys.platform != "win32" and pid > 1 and hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                fd = os.pidfd_open(pid)
                try:
                    proc = proc_dir / str(pid)
                    stat = (proc / "stat").read_text(encoding="utf-8")
                    argv = [part for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
                    expected = RUNNER_SCRIPT_PATH.encode("utf-8")
                    if stat.rsplit(")", 1)[1].split()[19] == birth and expected in argv[1:3]:
                        signal.pidfd_send_signal(fd, signal.SIGTERM)
                finally:
                    os.close(fd)
        except (OSError, ValueError, IndexError):
            pass
    tid_file = logs / "ouroboros-current-task-id.txt"
    task_id = tid_file.read_text(encoding="utf-8").strip() if tid_file.is_file() else ""
    if not task_id:
        return 0
    task_url = SERVER_URL + "/api/tasks/" + urllib.parse.quote(task_id)
    err_file = logs / "ouroboros-run.stderr.log"
    if interrupted:
        try:
            with urllib.request.urlopen(urllib.request.Request(task_url + "/cancel", data=b"{}"), timeout=5):
                pass
        except Exception as exc:
            err_file.open("a", encoding="utf-8").write("best-effort cancellation request failed: " + repr(exc) + "\n")
    try:
        with urllib.request.urlopen(task_url, timeout=10) as resp:
            latest = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        err_file.open("a", encoding="utf-8").write("best-effort task summary failed: " + repr(exc) + "\n")
        return 0
    (logs / "ouroboros-task-result.json").write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_file = logs / "ouroboros-run-summary.json"
    existing = {}
    if summary_file.is_file():
        try:
            existing = json.loads(summary_file.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    status = str(latest.get("status") or "")
    existing.update({
        "return_code": existing.get("return_code", 0),
        "task_status_code": 0 if status == "completed" else 1,
        "elapsed_sec": existing.get("elapsed_sec"),
        "task_id": latest.get("task_id") or latest.get("id") or task_id,
        "status": status,
        "reason_code": latest.get("reason_code"),
        "cost_usd": latest.get("cost_usd"),
        "prompt_tokens": latest.get("prompt_tokens"),
        "completion_tokens": latest.get("completion_tokens"),
        "total_rounds": latest.get("total_rounds"),
        "captured_after_cancellation": bool(interrupted),
        "captured_at": time.time(),
    })
    summary_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    with (logs / "ouroboros-run.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "type": "final", "task_id": task_id, "result": latest,
            "captured_after_cancellation": bool(interrupted),
        }, ensure_ascii=False) + "\n")
    return 0


def seed_capabilities(*, data_dir: str, src_dir: str, model: str, window_tokens: int, max_output_tokens: int) -> int:
    """Seed operator-verified window/output capabilities on the container's own dispatch target."""
    if src_dir and src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    os.environ["OUROBOROS_DATA_DIR"] = data_dir
    from ouroboros import config
    from ouroboros.capability_evidence import record_owner_ack
    from ouroboros.response_limits import dispatch_target, record_response_ack

    settings = config.load_settings()
    target = dispatch_target(model, settings)
    cap_route = target.get("capability_route") or {}
    provider = str(cap_route.get("provider") or target.get("provider") or "")
    route_model = str(cap_route.get("model") or model)
    win_base_url = str(cap_route.get("base_url") or "")
    out_base_url = str(cap_route.get("dispatch_base_url") or target.get("base_url") or "")
    root = pathlib.Path(data_dir)
    if window_tokens > 0:
        record_owner_ack(root, provider=provider, model=route_model, base_url=win_base_url, window_tokens=window_tokens)
    if max_output_tokens > 0:
        record_response_ack(root, provider=provider, model=route_model, base_url=out_base_url, max_output_tokens=max_output_tokens)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("run")
    cap = sub.add_parser("capture")
    cap.add_argument("--interrupted", action="store_true")
    seed = sub.add_parser("seed-capabilities")
    seed.add_argument("--data-dir", required=True)
    seed.add_argument("--src-dir", default="/opt/ouroboros-src")
    seed.add_argument("--model", required=True)
    seed.add_argument("--window", type=int, default=0)
    seed.add_argument("--max-output", type=int, default=0)
    args = parser.parse_args(argv)
    if args.cmd in (None, "run"):
        return run_task()
    if args.cmd == "capture":
        return capture_task_summary(interrupted=bool(args.interrupted))
    return seed_capabilities(
        data_dir=args.data_dir, src_dir=args.src_dir, model=args.model,
        window_tokens=args.window, max_output_tokens=args.max_output,
    )


if __name__ == "__main__":
    raise SystemExit(main())
