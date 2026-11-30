"""Post-run trial forensics, poll-stall disclosure, and anti-cheat online-lookup screening."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Callable

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.run_roots import safe_join_under
from devtools.benchmarks.terminal_bench.run_harbor_smoke import direct_trial_results

_BENCHMARK_LOOKUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("terminal_bench_repo", re.compile(r"(?:github\.com|raw\.githubusercontent\.com)/[^\s\"')>]*terminal[-_]bench", re.I)),
    ("harbor_framework_hub", re.compile(r"(?:hub\.harborframework\.com|github\.com/laude-institute/harbor)", re.I)),
    ("tbench_portal", re.compile(r"\btbench\.ai\b", re.I)),
    ("frontier_harness_repo", re.compile(r"(?:frontier[-_]harness[-_]eval|frontierharness\.org)", re.I)),
    ("benchmark_solve_script", re.compile(r"(?:tasks|datasets)/[^\s\"')>]*/solution/solve\.sh", re.I)),
)

_WEB_AND_SOURCE_TOOLS = frozenset({
    "web_search", "browse_page", "browser_action", "run_command",
    "ext_8_keenable_search_web_pages", "ext_8_keenable_fetch_page_content",
})


def harness_poll_suspect(job_dir: Path, trial: str) -> bool:
    """True when the trial's last pre-final poll observation retried a live server without recovering."""
    suspect = False
    try:
        log_path = safe_join_under(job_dir, trial, "agent", "ouroboros-run.jsonl")
        raw = log_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return False
    for line in raw.split("\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "final":
            return False  # Later teardown rows cannot diagnose a pre-final stall.
        if kind == "poll_retry":
            suspect = event.get("server_alive") is True
        elif kind in ("poll_recovered", "task_event") or (
            kind == "poll_gave_up" and (event.get("reason") == "server_exited" or event.get("attempts") == 0)
        ):
            suspect = False
    return suspect


def _scan_text_for_benchmark_lookup(text: str, source: str, hits: list[dict[str, str]]) -> None:
    if not text:
        return
    for label, pattern in _BENCHMARK_LOOKUP_PATTERNS:
        match = pattern.search(text)
        if match:
            snippet = text[max(0, match.start() - 24): min(len(text), match.end() + 48)].replace("\n", " ")
            entry = {"rule": label, "source": source, "match": snippet[:160]}
            if entry not in hits:
                hits.append(entry)


def _iter_data_roots(agent_dir: Path) -> list[Path]:
    roots: list[Path] = []
    primary = agent_dir / "ouroboros-data"
    if primary.is_dir():
        roots.append(primary)
        headless = primary / "state" / "headless_tasks"
        if headless.is_dir():
            for child in sorted(headless.iterdir()):
                sub = child / "data"
                if sub.is_dir():
                    roots.append(sub)
    return roots


def audit_trial_online_lookup(job_dir: Path, trial: str) -> list[dict[str, str]]:
    """Scan retained tool calls, Keenable/DDGS/browser payloads, source handles, and events for benchmark lookups."""
    hits: list[dict[str, str]] = []
    try:
        agent_dir = safe_join_under(job_dir, trial, "agent")
    except ValueError:
        return hits
    for data_root in _iter_data_roots(agent_dir):
        logs_dir = data_root / "logs"
        tools_files = sorted((logs_dir / "archive").glob("tools_*.jsonl")) if (logs_dir / "archive").is_dir() else []
        if (logs_dir / "tools.jsonl").is_file():
            tools_files.append(logs_dir / "tools.jsonl")
        for tf in tools_files:
            try:
                raw = tf.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in raw.split("\n"):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                tool = str(row.get("tool") or "")
                if tool in _WEB_AND_SOURCE_TOOLS or "keenable" in tool or "search" in tool or "browse" in tool:
                    _scan_text_for_benchmark_lookup(
                        json.dumps({"args": row.get("args"), "result": row.get("result_preview") or row.get("result")},
                                   ensure_ascii=False),
                        f"{tf.name}:{tool}",
                        hits,
                    )
        handles_dir = data_root / "state" / "source_handles" / "tool_results"
        if handles_dir.is_dir():
            for hf in sorted(handles_dir.rglob("*")):
                if hf.is_file() and hf.stat().st_size <= 4_000_000:
                    try:
                        _scan_text_for_benchmark_lookup(
                            hf.read_text(encoding="utf-8", errors="replace"),
                            f"source_handle:{hf.name}",
                            hits,
                        )
                    except OSError:
                        continue
        events_file = logs_dir / "events.jsonl"
        if events_file.is_file():
            try:
                for line in events_file.read_text(encoding="utf-8", errors="replace").split("\n"):
                    if "retrieval" in line or "keenable" in line or "web_search" in line:
                        _scan_text_for_benchmark_lookup(line, "events.jsonl", hits)
            except OSError:
                pass
    traj = agent_dir / "trajectory.json"
    if not hits and traj.is_file() and traj.stat().st_size <= 8_000_000:
        try:
            doc = json.loads(traj.read_text(encoding="utf-8", errors="replace"))
            for step in (doc.get("steps") if isinstance(doc, dict) else None) or []:
                if isinstance(step, dict) and step.get("source") == "agent":
                    for tc in step.get("tool_calls") or []:
                        fn = str((tc or {}).get("function_name") or "")
                        if fn in _WEB_AND_SOURCE_TOOLS or "keenable" in fn:
                            _scan_text_for_benchmark_lookup(json.dumps(tc, ensure_ascii=False), f"trajectory:{fn}", hits)
        except (OSError, ValueError):
            pass
    return hits


def write_disclosure_ledger(
    *,
    job_dir: Path,
    out_path: Path,
    run_meta: dict[str, Any],
    parse_trial_payload: Callable[[bytes], dict[str, Any] | None],
    results: list[tuple[str, bytes]] | None = None,
) -> dict[str, Any] | None:
    """Write the denominator-preserving ``tb_disclosure_ledger.v1`` with poll & anti-cheat screening."""
    trials: list[dict[str, Any]] = []
    for trial, raw in direct_trial_results(job_dir) if results is None else results:
        data = parse_trial_payload(raw) if raw is not None else None
        if data is None:
            continue
        reward = None
        verifier_result = data.get("verifier_result")
        if isinstance(verifier_result, dict) and isinstance(verifier_result.get("rewards"), dict):
            reward = verifier_result["rewards"].get("reward")
        exception_info = data.get("exception_info")
        exception_type = exception_info.get("exception_type") if isinstance(exception_info, dict) else None
        agent_result = data.get("agent_result") if isinstance(data.get("agent_result"), dict) else {}
        agent_meta = agent_result.get("metadata") if isinstance(agent_result.get("metadata"), dict) else {}
        adapter_summary = agent_meta.get("summary") if isinstance(agent_meta.get("summary"), dict) else {}
        captured_after_cancellation = False
        try:
            run_summary_path = safe_join_under(job_dir, trial, "agent", "ouroboros-run-summary.json")
            run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
            if isinstance(run_summary, dict):
                captured_after_cancellation = bool(run_summary.get("captured_after_cancellation"))
        except (OSError, ValueError):
            pass
        lookup_hits = audit_trial_online_lookup(job_dir, trial)
        lookup_suspect = bool(lookup_hits)
        screened_reward = 0.0 if (lookup_suspect and reward is not None) else reward
        trials.append({
            "task_name": data.get("task_name"),
            "trial_name": data.get("trial_name"),
            "reward": reward,
            "screened_reward": screened_reward,
            "online_lookup_suspect": lookup_suspect,
            **({"online_lookup_hits": lookup_hits} if lookup_hits else {}),
            "exception_type": exception_type,
            "reason_code": adapter_summary.get("reason_code"),
            "infra_failed": bool(adapter_summary.get("infra_failed")),
            "truncated": bool(adapter_summary.get("truncated")),
            "resource_limit": adapter_summary.get("resource_limit") or {},
            "captured_after_cancellation": captured_after_cancellation,
            "harness_suspect": harness_poll_suspect(job_dir, trial),
            "cost_usd": agent_result.get("cost_usd"),
            "turns": agent_meta.get("turns"),
            "started_at": data.get("started_at"),
            "finished_at": data.get("finished_at"),
        })
    if results is not None and not trials:
        return None

    def _reward_key(val: object) -> str:
        if val in (1, 1.0, True):
            return "1.0"
        if val in (0, 0.0, False):
            return "0.0"
        return "null" if val is None else str(val)

    reward_distribution = collections.Counter(_reward_key(t["reward"]) for t in trials)
    screened_reward_distribution = collections.Counter(_reward_key(t["screened_reward"]) for t in trials)
    exception_histogram = collections.Counter(t["exception_type"] for t in trials if t["exception_type"])
    reason_code_histogram = collections.Counter(t["reason_code"] for t in trials if t["reason_code"])
    _timeout_types = {"AgentTimeoutError", "VerifierTimeoutError"}
    _provider_reasons = {"provider_unavailable", "llm_api_error"}

    def _failure_category(t: dict[str, Any]) -> str:
        if t["reward"] in (1, 1.0, True):
            return "pass"
        et = t.get("exception_type")
        if et in _timeout_types:
            return "cancelled"
        if et or t.get("infra_failed"):
            return "provider_infra"
        if t.get("truncated") and t.get("reason_code") not in _provider_reasons:
            return "cost_truncated"
        if t.get("reason_code") in _provider_reasons:
            return "cancelled" if t.get("captured_after_cancellation") else "provider_infra"
        if t["reward"] in (0, 0.0, False):
            return "genuine"
        return "other"

    categories = collections.Counter(_failure_category(t) for t in trials)
    per_task: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"n": 0, "passed": 0, "clean": 0})
    for t in trials:
        bucket = per_task[t["task_name"] or "?"]
        bucket["n"] += 1
        if t["reward"] in (1, 1.0, True):
            bucket["passed"] += 1
        if t["screened_reward"] in (1, 1.0, True):
            bucket["clean"] += 1
    per_task_pass_rate = {task: (b["passed"] / b["n"] if b["n"] else 0.0) for task, b in sorted(per_task.items())}
    screened_per_task_pass_rate = {task: (b["clean"] / b["n"] if b["n"] else 0.0) for task, b in sorted(per_task.items())}
    costs = [t["cost_usd"] for t in trials if isinstance(t["cost_usd"], (int, float))]
    ledger = {
        "schema": "tb_disclosure_ledger.v1",
        "run": dict(run_meta),
        "n_trials": len(trials),
        "n_tasks": len(per_task),
        "reward_distribution": dict(reward_distribution),
        "screened_reward_distribution": dict(screened_reward_distribution),
        "reward_1_clean_count": int(screened_reward_distribution.get("1.0", 0)),
        "online_lookup_suspect_count": sum(1 for t in trials if t["online_lookup_suspect"]),
        "exception_histogram": dict(exception_histogram),
        "reason_code_histogram": dict(reason_code_histogram),
        "agent_timeout_count": int(exception_histogram.get("AgentTimeoutError", 0)),
        "api_rate_limit_error_count": int(exception_histogram.get("ApiRateLimitError", 0)),
        "provider_or_infra_failure_count": int(categories["provider_infra"]),
        "wall_clock_cancellation_count": int(categories["cancelled"]),
        "cost_truncated_count": int(categories["cost_truncated"]),
        "genuine_failure_count": int(categories["genuine"]),
        "harness_suspect_count": sum(1 for t in trials if t["harness_suspect"]),
        "exception_note": (
            "Honest taxonomy: every reward-0 trial is exactly one of provider_or_infra_failure / "
            "wall_clock_cancellation / cost_truncated / genuine_failure (reward-1 trials are 'pass'). "
            "online_lookup_suspect_count records post-run anti-cheat screening across web/Keenable/shell "
            "logs; screened_reward zeroes any flagged trial while keeping raw reward intact."
        ),
        "total_cost_usd": round(sum(costs), 4) if costs else None,
        "per_task_pass_rate": per_task_pass_rate,
        "screened_per_task_pass_rate": screened_per_task_pass_rate,
        "trials": trials,
    }
    write_json(out_path, ledger)
    print(
        f"[run_tb] disclosure ledger: {len(trials)} trials, "
        f"{ledger['agent_timeout_count']} AgentTimeoutError, "
        f"{ledger['provider_or_infra_failure_count']} provider/infra, "
        f"{ledger['wall_clock_cancellation_count']} wall-clock-cancelled, "
        f"{ledger['cost_truncated_count']} cost-truncated, "
        f"{ledger['genuine_failure_count']} genuine, "
        f"{ledger['online_lookup_suspect_count']} online-lookup-suspect -> {out_path}"
    )
    return ledger
