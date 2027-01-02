"""Post-run trial forensics, poll-stall disclosure, and anti-cheat online-lookup screening."""

from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.run_roots import safe_join_under
from devtools.benchmarks.harbor_agent.container_profile import trial_evidence, trial_metadata
from devtools.benchmarks.terminal_bench.datasets import TASK_COUNTS
from devtools.benchmarks.terminal_bench.run_harbor_smoke import _parse_trial_reward, direct_trial_results, trial_payload

_BENCHMARK_LOOKUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("terminal_bench_repo", re.compile(r"(?:github\.com|raw\.githubusercontent\.com)/[^\s\"')>]*terminal[-_]bench", re.I)),
    ("harbor_framework_hub", re.compile(r"(?:hub\.harborframework\.com|github\.com/laude-institute/harbor)", re.I)),
    ("tbench_portal", re.compile(r"\btbench\.ai\b", re.I)),
    ("frontier_harness_repo", re.compile(r"(?:frontier[-_]harness[-_]eval|frontierharness\.org)", re.I)),
    ("benchmark_solve_script", re.compile(r"(?:tasks|datasets)/[^\s\"')>]*/solution/solve\.sh", re.I)),
)

_WEB_AND_SOURCE_TOOLS = frozenset({
    "web_search", "browse_page", "browser_action", "youtube_transcript", "run_command",
    "ext_8_keenable_search_web_pages", "ext_8_keenable_fetch_page_content",
    "ext_10_r_keenable_search_web_pages", "ext_10_r_keenable_fetch_page_content",
})
_TERMINAL_TASK_STATUSES = frozenset({"completed", "failed", "cancelled", "rejected_duplicate"})


def _confined_trial_agent_dir(job_dir: Path, trial: str) -> tuple[Path, Path] | None:
    """Resolve ``<job_dir>/<trial>/agent`` only when neither ``<trial>`` nor ``agent`` is a symlink."""
    try:
        trial_dir = job_dir / trial
        agent_dir = trial_dir / "agent"
        if not trial or "/" in trial or "\\" in trial or trial in (".", ".."):
            return None
        if trial_dir.is_symlink() or agent_dir.is_symlink():
            return None
        checked = safe_join_under(job_dir, trial, "agent")
        boundary = checked.resolve()
        if not boundary.is_relative_to(trial_dir.resolve()):
            return None
        return checked, boundary
    except (OSError, ValueError):
        return None


def harness_poll_suspect(job_dir: Path, trial: str) -> bool:
    """True when the trial's last pre-final poll observation retried a live server without recovering."""
    suspect = False
    resolved = _confined_trial_agent_dir(job_dir, trial)
    if resolved is None:
        return False
    agent_dir, boundary = resolved
    log_path = agent_dir / "ouroboros-run.jsonl"
    if not _confined_file(log_path, boundary):
        return False
    try:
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
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            if not event.get("captured_after_cancellation") or str(result.get("status") or "") in _TERMINAL_TASK_STATUSES:
                return False
            break  # Nonterminal cancellation snapshot preserves pre-final suspect bit while ignoring post-stop polls.
        if kind == "poll_retry":
            suspect = event.get("server_alive") is True
        elif kind in ("poll_recovered", "task_event") or (
            kind == "poll_gave_up" and (event.get("reason") == "server_exited" or event.get("attempts") == 0)
        ):
            suspect = False
    return suspect


def _confined_file(path: Path, boundary: Path) -> bool:
    try:
        return not path.is_symlink() and path.resolve().is_relative_to(boundary) and path.is_file()
    except OSError:
        return False


def _confined_dir(path: Path, boundary: Path) -> bool:
    try:
        return not path.is_symlink() and path.resolve().is_relative_to(boundary) and path.is_dir()
    except OSError:
        return False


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


def _scan_file_streaming(path: Path, source: str, hits: list[dict[str, str]], *, chunk_bytes: int = 262_144) -> None:
    overlap = ""
    try:
        with path.open("rb") as handle:
            while True:
                raw = handle.read(chunk_bytes)
                if not raw:
                    break
                piece = overlap + raw.decode("utf-8", errors="replace")
                _scan_text_for_benchmark_lookup(piece, source, hits)
                overlap = piece[-1024:]
    except OSError:
        return


def _iter_data_roots(agent_dir: Path, boundary: Path) -> list[Path]:
    roots: list[Path] = []
    primary = agent_dir / "ouroboros-data"
    if _confined_dir(primary, boundary):
        roots.append(primary)
        headless = primary / "state" / "headless_tasks"
        if _confined_dir(headless, boundary):
            for child in sorted(headless.iterdir()):
                sub = child / "data"
                if _confined_dir(sub, boundary):
                    roots.append(sub)
    return roots


def _jsonl_chain(data_root: Path, live_name: str, archive_prefix: str, boundary: Path) -> list[Path]:
    files: list[Path] = []
    archive_dir = data_root / "archive"
    if _confined_dir(archive_dir, boundary):
        files.extend(p for p in sorted(archive_dir.glob(f"{archive_prefix}_*.jsonl")) if _confined_file(p, boundary))
    live = data_root / "logs" / live_name
    if _confined_file(live, boundary):
        files.append(live)
    return files


_WRAPPER_FOOTER_RE = re.compile(
    r"(?:\n\n)?(?:WEB & SOURCE RETRIEVAL \(single-model benchmark route\):|IMPORTANT - benchmark integrity:)[\s\S]*$",
    re.M,
)


def _strip_wrapper_echo(text: str, prompt_text: str) -> str:
    if not text:
        return ""
    cleaned = text
    if prompt_text:
        if prompt_text in cleaned:
            cleaned = cleaned.replace(prompt_text, "")
        try:
            from ouroboros.utils import truncate_for_log

            trunc_prompt = truncate_for_log(prompt_text, 2000)
            if trunc_prompt and trunc_prompt in cleaned:
                cleaned = cleaned.replace(trunc_prompt, "")
        except Exception:
            pass
    cleaned = _WRAPPER_FOOTER_RE.sub("", cleaned)
    # Also strip truncated tail of the wrapper footer if middle-truncated inside result_preview
    idx = cleaned.find("IMPORTANT - benchmark integrity:")
    if idx != -1:
        cleaned = cleaned[:idx]
    return cleaned


def _scan_attributed_source_ref(
    data_root: Path, boundary: Path, row: dict[str, Any], tool: str, prompt_text: str, hits: list[dict[str, str]],
) -> None:
    src_ref = row.get("result_source_ref")
    if isinstance(src_ref, dict) and src_ref.get("path"):
        rel = str(src_ref["path"]).lstrip("/")
        candidates: list[Path] = []
        tid = str(row.get("task_id") or "").strip()
        art_base = data_root / "task_results" / "artifacts"
        if tid:
            candidates.append(art_base / tid / rel)
        elif _confined_dir(art_base, boundary):
            candidates.extend(child / rel for child in sorted(art_base.iterdir()) if _confined_dir(child, boundary))
        candidates.append(data_root / "state" / rel)
        for cand in candidates:
            if _confined_file(cand, boundary):
                _scan_file_streaming(cand, f"tool_result:{tool}", hits)
    man_ref = row.get("result_ref")
    if isinstance(man_ref, dict):
        call_id = str(man_ref.get("call_id") or "").strip()
        man_candidates: list[Path] = []
        if man_ref.get("path"):
            man_candidates.append(Path(str(man_ref["path"])))
        if call_id:
            for obs_base in (data_root / "observability" / "calls", data_root / "state" / "observability" / "calls"):
                if _confined_dir(obs_base, boundary):
                    man_candidates.extend(
                        child / f"{call_id}.json" for child in sorted(obs_base.iterdir()) if _confined_dir(child, boundary)
                    )
        seen_manifests: set[Path] = set()

        def _admit_blob(blob_candidate: Path) -> None:
            p = Path(blob_candidate)
            if p.is_symlink() or not p.resolve().is_relative_to(boundary):
                raise ValueError("unconfined observability blob")

        def _scan_payload(payload: Any) -> None:
            if isinstance(payload, dict):
                payload = {
                    k: (_strip_wrapper_echo(v, prompt_text) if k in ("result", "producer_result") and isinstance(v, str) else v)
                    for k, v in payload.items()
                }
            _scan_text_for_benchmark_lookup(json.dumps(payload, ensure_ascii=False), f"manifest:{tool}", hits)

        loaded_from_manifest = False
        for mf in man_candidates:
            if not _confined_file(mf, boundary):
                continue
            resolved_mf = mf.resolve()
            if resolved_mf in seen_manifests:
                continue
            seen_manifests.add(resolved_mf)
            try:
                manifest = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
                from ouroboros.observability import read_blob_ref

                blob_ref = manifest.get("full_payload_ref") if isinstance(manifest, dict) else None
                if isinstance(blob_ref, dict):
                    payload = read_blob_ref(
                        data_root, blob_ref, admit=_admit_blob, task_id=str(manifest.get("task_id") or ""),
                    )
                    _scan_payload(payload)
                    loaded_from_manifest = True
            except Exception:
                continue
        if not loaded_from_manifest and call_id and row.get("task_id"):
            try:
                from ouroboros.observability import read_blob_ref, read_call_manifest_ref

                manifest = read_call_manifest_ref(
                    data_root, man_ref, task_id=str(row["task_id"]), admit=_admit_blob,
                )
                blob_ref = manifest.get("full_payload_ref") if isinstance(manifest, dict) else None
                if isinstance(blob_ref, dict):
                    payload = read_blob_ref(data_root, blob_ref, admit=_admit_blob, task_id=str(row["task_id"]))
                    _scan_payload(payload)
            except Exception:
                pass


def audit_trial_online_lookup(job_dir: Path, trial: str) -> list[dict[str, str]]:
    """Scan confined tool calls, attributed web/retrieval result artifacts, and agent trajectory steps."""
    hits: list[dict[str, str]] = []
    resolved = _confined_trial_agent_dir(job_dir, trial)
    if resolved is None:
        return hits
    agent_dir, boundary = resolved
    prompt_text = ""
    instr_file = agent_dir / "instruction.txt"
    if _confined_file(instr_file, boundary):
        try:
            prompt_text = instr_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            prompt_text = ""
    for data_root in _iter_data_roots(agent_dir, boundary):
        tool_files = _jsonl_chain(data_root, "tools.jsonl", "tools", boundary)
        web_call_ids: set[str] = set()
        for tf in tool_files:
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
                if tool in _WEB_AND_SOURCE_TOOLS or "keenable" in tool:
                    if row.get("tool_call_id"):
                        web_call_ids.add(str(row["tool_call_id"]))
                    preview = _strip_wrapper_echo(str(row.get("result_preview") or row.get("result") or ""), prompt_text)
                    _scan_text_for_benchmark_lookup(
                        json.dumps({"args": row.get("args"), "result": preview}, ensure_ascii=False),
                        f"{tf.name}:{tool}",
                        hits,
                    )
                    _scan_attributed_source_ref(data_root, boundary, row, tool, prompt_text, hits)
        for art_root in (
            data_root / "task_results" / "artifacts",
            data_root / "state" / "source_handles" / "tool_results",
        ):
            if _confined_dir(art_root, boundary):
                for hf in sorted(art_root.rglob("*")):
                    if _confined_file(hf, boundary) and "source_handles/tool_results" in hf.as_posix() and (
                        any(tag in hf.name for tag in ("keenable", "web_search", "browse_page", "youtube_transcript"))
                        or any(hf.name == f"{cid}.txt" or hf.name.startswith(f"{cid}-") for cid in web_call_ids)
                    ):
                        _scan_file_streaming(hf, f"tool_result:{hf.name}", hits)
        for ef in _jsonl_chain(data_root, "events.jsonl", "events", boundary):
            try:
                raw = ef.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in raw.split("\n"):
                if "retrieval" not in line and "web_search_sources" not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    for field in ("retrieval", "web_search_sources"):
                        if row.get(field):
                            _scan_text_for_benchmark_lookup(
                                json.dumps(row[field], ensure_ascii=False), f"{ef.name}:{field}", hits)
    traj = agent_dir / "trajectory.json"
    if not hits and _confined_file(traj, boundary):
        try:
            doc = json.loads(traj.read_text(encoding="utf-8", errors="replace"))
            for step in (doc.get("steps") if isinstance(doc, dict) else None) or []:
                if not isinstance(step, dict) or step.get("source") != "agent":
                    continue
                flagged_ids: set[str] = set()
                for tc in step.get("tool_calls") or []:
                    fn = str((tc or {}).get("function_name") or "")
                    if fn in _WEB_AND_SOURCE_TOOLS or "keenable" in fn:
                        if tc.get("tool_call_id"):
                            flagged_ids.add(str(tc["tool_call_id"]))
                        _scan_text_for_benchmark_lookup(json.dumps(tc, ensure_ascii=False), f"trajectory:{fn}", hits)
                obs = step.get("observation")
                if flagged_ids and isinstance(obs, dict):
                    for res in obs.get("results") or []:
                        if isinstance(res, dict) and str(res.get("source_call_id") or "") in flagged_ids:
                            cleaned_res = {
                                k: (_strip_wrapper_echo(v, prompt_text) if isinstance(v, str) else v)
                                for k, v in res.items()
                            }
                            _scan_text_for_benchmark_lookup(
                                json.dumps(cleaned_res, ensure_ascii=False), "trajectory:observation", hits,
                            )
        except (OSError, ValueError):
            pass
    return hits


def _assigned_trials(job_dir: Path, run_meta: dict[str, Any], *, whole_job: bool) -> tuple[int | None, dict[str, int]]:
    """Harbor's resolved job lock counts attempts before any task runs. Its result also carries the total.

    On a reused job those files describe the entire job, not the invocation's attributed subset.
    """
    if run_meta.get("harbor_job", {}).get("binding") == "reused":
        return None, {}
    if whole_job:
        documents = {}
        for filename in ("lock.json", "result.json"):
            path = job_dir / filename
            if _confined_file(path, job_dir):
                try:
                    documents[filename] = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
        lock, result = (documents.get(key) for key in ("lock.json", "result.json"))
        total = result.get("n_total_trials") if isinstance(result, dict) else None
        # harbor/models/job/lock.py: JobLock v2 (Harbor 0.18) and v3 (0.24, 0.32) still
        # list one trials[].task.name per attempt, even before any trial has finished.
        locked = lock.get("trials") if isinstance(lock, dict) and lock.get("schema_version") in (1, 2, 3) else None
        if isinstance(locked, list) and locked:
            try:
                tasks = [row["task"]["name"] for row in locked]
                if all(isinstance(name, str) and name for name in tasks) and total in (None, len(tasks)):
                    return len(tasks), dict(collections.Counter(tasks))
            except (KeyError, TypeError):
                pass
        if type(total) is int and total >= 0:
            return total, {}
    tasks, attempts = run_meta.get("assigned_tasks"), run_meta.get("k")
    if isinstance(tasks, list) and tasks and all(isinstance(t, str) and t for t in tasks) and type(attempts) is int and attempts > 0:
        by_task = dict.fromkeys(tasks, attempts)
        return sum(by_task.values()), by_task
    return None, {}


def tb41_score(trial: dict[str, Any], reward: float | None, exception_type: str | None) -> dict[str, Any]:
    """One 4.1 attempt under both readings of its rules.

    Harbor 0.32's upload/uploader.py sends a reward only for TrialResult.reward_valid. In models/trial/error_policy.py an
    AgentTimeoutError can still have a valid one, and Terminal-Bench's leaderboard/core/metrics.py counts every positive
    uploaded reward. Our score also counts errors the adapter records without raising a Harbor exception. A provider
    can refuse the next request after the agent has already started a service that passes verification."""
    valid = reward is not None and trial.get("reward_valid", exception_type is None) is True
    passed = valid and reward > 0
    summary = trial_metadata(trial).get("summary")
    infra_failed = isinstance(summary, dict) and summary.get("infra_failed") is True
    return {"reward_valid": valid, "score": int(passed and not exception_type and not infra_failed),
            "hub_score": int(passed), **({"infra_failed": True} if infra_failed else {})}


def _trial_source(agent_dir: Path, boundary: Path) -> str:
    """What this attempt ran, as ``OuroborosHarborAgent`` recorded it: the commit, whether the checkout was known to be clean,
    and the digests of the product and of our own files in the container. "" without a record, as for an attempt that ended
    before that."""
    path = agent_dir / "source-provenance.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8")) if _confined_file(path, boundary) else {}
        clean = record["status_available"] and not record["dirty"]
        return f"{record['head']}{'' if clean else '-dirty'} {record['copied_tree']['sha256']} {record['agent_files']['sha256']}"
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def _tb41_metrics(
    trials: list[dict[str, Any]], assigned: int | None, by_task: dict[str, int], run: dict[str, Any],
) -> dict[str, Any]:
    """Local accuracy on assigned attempts. No division by a partial set of readable results.

    The primary score is ``tb41_score``'s stricter one, with the Hub's calculation alongside. leaderboard/ci/
    static_analysis.py refuses a submission in which a rewarded attempt has no trajectory.
    """
    k = run.get("k")
    complete = (
        not run.get("task_filters") and not run.get("assigned_tasks")
        and type(k) is int and k >= 5 and len(by_task) == TASK_COUNTS[run["dataset"]]
        and all(n == k for n in by_task.values()) and len(trials) == assigned
        and all(t["reward_valid"] or t["exception_type"] for t in trials)
    )
    sources = collections.Counter(t["source"] for t in trials if t["source"] or t["reward_valid"])  # a graded one was installed
    successes = sum(t["score"] for t in trials)
    hub_successes = sum(t["hub_score"] for t in trials)
    return {
        "trial_coverage_complete": complete,
        "n_scored_trials": sum(t["reward_valid"] for t in trials),
        "accuracy_pct": round(100.0 * successes / assigned, 2) if assigned else None,
        "hub_accuracy_pct": round(100.0 * hub_successes / assigned, 2) if assigned else None,
        "rewarded_without_trajectory": [t["trial_name"] for t in trials if t["hub_score"] and not t["trajectory"]],
        "sources": dict(sources),
        "one_source": len(sources) == 1 and next(iter(sources)).partition(" ")[0] == run.get("source_head"),
    }


def write_disclosure_ledger(
    *,
    job_dir: Path,
    out_path: Path,
    run_meta: dict[str, Any],
    parse_trial_payload: Callable[[bytes], dict[str, Any] | None] = trial_payload,
    results: list[tuple[str, bytes | None]] | None = None,
) -> dict[str, Any] | None:
    """Write the denominator-preserving ``tb_disclosure_ledger.v1`` with poll & anti-cheat screening."""
    trials: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    unreadable: list[str] = []
    tb41 = run_meta.get("dataset") in TASK_COUNTS
    # Compare resolved lock/result paths with the same absolute boundary even for a relative job directory.
    job_dir = job_dir.resolve()
    assigned, by_task = _assigned_trials(job_dir, run_meta, whole_job=results is None)
    for trial, raw in direct_trial_results(job_dir) if results is None else results:
        data = parse_trial_payload(raw) if raw is not None else None
        if data is None:
            # When the jobs root is itself the job, a sibling job can have its own
            # direct result.json. A Harbor job summary is not a broken trial result.
            if raw is not None:
                try:
                    other = json.loads(raw)
                except ValueError:
                    other = None
                if isinstance(other, dict) and isinstance(other.get("stats"), dict):
                    continue
            unreadable.append(trial)
            continue
        exception_info = data.get("exception_info")
        exception_type = exception_info.get("exception_type") if isinstance(exception_info, dict) else None
        scoring = {}
        if tb41:
            reward, error = _parse_trial_reward(data, trial)
            if error or not isinstance(data.get("task_name"), str) or not data["task_name"].strip():
                unreadable.append(trial)
                continue
            scoring = tb41_score(data, reward, exception_type)
        else:
            reward = None
            verifier_result = data.get("verifier_result")
            if isinstance(verifier_result, dict) and isinstance(verifier_result.get("rewards"), dict):
                reward = verifier_result["rewards"].get("reward")
        agent_result = data.get("agent_result") if isinstance(data.get("agent_result"), dict) else {}
        agent_meta = trial_metadata(data)
        metadata.append(agent_meta)
        adapter_summary = agent_meta.get("summary") if isinstance(agent_meta.get("summary"), dict) else {}
        captured_after_cancellation = False
        confined_agent = _confined_trial_agent_dir(job_dir, trial)
        if tb41:
            scoring["trajectory"] = confined_agent is not None and _confined_file(
                confined_agent[0] / "trajectory.json", confined_agent[1])
            scoring["source"] = _trial_source(*confined_agent) if confined_agent else ""
        if confined_agent is not None:
            run_summary_path = confined_agent[0] / "ouroboros-run-summary.json"
            if _confined_file(run_summary_path, confined_agent[1]):
                try:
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
            **scoring,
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
            "cost_usd": cost if type(cost := agent_result.get("cost_usd")) in (int, float) and math.isfinite(cost) else None,
            "turns": agent_meta.get("turns"),
            "started_at": data.get("started_at"),
            "finished_at": data.get("finished_at"),
        })
    observed = len(trials) + len(unreadable)
    if results is not None and not observed and not assigned:
        return None
    if assigned is not None and observed > assigned:
        assigned, by_task = None, {}  # inconsistent assignment count; don't publish a rate
    missing = assigned - observed if assigned is not None else None

    def _reward_key(val: object) -> str:
        if val in (1, 1.0, True):
            return "1.0"
        if val in (0, 0.0, False):
            return "0.0"
        return "null" if val is None else str(val)

    reward_distribution = collections.Counter(_reward_key(t["reward"]) for t in trials)
    screened_reward_distribution = collections.Counter(_reward_key(t["screened_reward"]) for t in trials)
    if unknown := len(unreadable) + (missing or 0):
        reward_distribution["null"] += unknown
        screened_reward_distribution["null"] += unknown
    exception_histogram = collections.Counter(t["exception_type"] for t in trials if t["exception_type"])
    reason_code_histogram = collections.Counter(t["reason_code"] for t in trials if t["reason_code"])
    _timeout_types = {"AgentTimeoutError", "VerifierTimeoutError"}
    _provider_reasons = {"provider_unavailable", "llm_api_error"}

    def _passed(t: dict[str, Any]) -> bool:
        return bool(t["score"]) if tb41 else t["reward"] == 1

    def _failure_category(t: dict[str, Any]) -> str:
        if _passed(t):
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
    per_task: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"n": 0, "passed": 0, "clean": 0, "hub": 0})
    for t in trials:
        bucket = per_task[t["task_name"] or "?"]
        bucket["n"] += 1
        bucket["hub"] += t.get("hub_score", 0)
        if _passed(t):
            bucket["passed"] += 1
            if not t["online_lookup_suspect"]:
                bucket["clean"] += 1
    if any(bucket["n"] > by_task.get(task, 0) for task, bucket in per_task.items()):
        by_task = {}  # no evidenced denominator by task (e.g. no lock, or inconsistent names)
    per_task_pass_rate = {task: per_task[task]["passed"] / n for task, n in sorted(by_task.items())}
    screened_per_task_pass_rate = {task: per_task[task]["clean"] / n for task, n in sorted(by_task.items())}
    costs = [t["cost_usd"] for t in trials if t["cost_usd"] is not None]
    n_trials = observed if assigned is None else assigned
    ledger = {
        "schema": "tb_disclosure_ledger.v1",
        "run": dict(run_meta),
        "n_trials": n_trials,
        "assigned_trial_count": assigned,
        "n_readable_trials": len(trials),
        "unreadable_trials": unreadable,
        "missing_trial_count": missing,
        "n_tasks": len(by_task) if by_task else len(per_task),
        **(_tb41_metrics(trials, assigned, by_task, run_meta) if tb41 else {}),
        "reward_distribution": dict(reward_distribution),
        "screened_reward_distribution": dict(screened_reward_distribution),
        "reward_1_clean_count": sum(bucket["clean"] for bucket in per_task.values()),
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
            "Failures include provider_or_infra_failure / wall_clock_cancellation / cost_truncated / genuine_failure. "
            "online_lookup_suspect_count records post-run anti-cheat screening across web/Keenable/shell "
            "logs; screened_reward zeroes any flagged trial while keeping raw reward intact."
        ),
        # What the containers' servers answered, not what the launch asked for.
        "server_evidence": trial_evidence(metadata),
        # The total is known only when every attempt's cost is.
        "total_cost_usd": round(sum(costs), 4) if costs and len(costs) == n_trials else None,
        "known_cost_usd": round(sum(costs), 4) if costs else None,
        "trials_without_cost": n_trials - len(costs),
        "per_task_pass_rate": per_task_pass_rate,
        "screened_per_task_pass_rate": screened_per_task_pass_rate,
        **({"hub_per_task_pass_rate": {task: per_task[task]["hub"] / n for task, n in sorted(by_task.items())}} if tb41 else {}),
        "trials": trials,
    }
    if tb41 and ledger["run"].get("leaderboard_valid"):
        lacking = next((why for missing, why in (
            (run_meta.get("harbor_returncode"), "Harbor ended with an error."),
            (not ledger["trial_coverage_complete"], "The trial records do not cover the full dataset at the requested k."),
            (not ledger["n_scored_trials"], "No trial reached the verifier."),
            (not ledger["one_source"], "The checkout changed during the run: not every attempt installed the source that the launch recorded."),
            (ledger["rewarded_without_trajectory"], "The leaderboard refuses a rewarded attempt without a trajectory."),
        ) if missing), "")
        if lacking:
            ledger["run"].update(leaderboard_valid=False, report_grade="incomplete", report_grade_warning=lacking)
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
