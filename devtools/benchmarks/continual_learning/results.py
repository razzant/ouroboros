"""Normalize CL-Bench run artifacts without starting or importing the external runner."""
from __future__ import annotations

import json
import pathlib

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.run_profile import task_receipt

# Honest label for an instance the bridge recovered from the shim's full
# ``instance_outcomes`` list: officially scored, but closed as a side effect of another
# question's step, so the agent never had its own turn on it. Written by the tracked
# operator patch ``clb_multi_instance_outcomes.v6746.patch``; read here for disclosure.
AUTO_RESOLVED_STATUS = "auto_resolved_no_agent_turn"
DISABLED_TOOLS_KEY = "CLBENCH_SOLVE_DISABLED_TOOLS"  # read by the external bridge, no product setting


def bare_model(model: str) -> str:
    """litellm ``openrouter/anthropic/claude-sonnet-4.6`` -> Ouroboros ``anthropic/claude-sonnet-4.6``."""
    text = str(model or "").strip()
    return text.split("openrouter/", 1)[-1] if text.startswith("openrouter/") else text


def _mean(rewards: dict, questions: set) -> float | None:
    """The mean over all of ``questions``: one without a reward earned nothing. ``None`` when no reward arrived."""
    scored = [rewards[question] for question in questions if rewards.get(question) is not None]
    return round(sum(scored) / len(questions), 4) if scored else None


def read_object(path: pathlib.Path) -> dict:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def collect_results(run_dir: pathlib.Path) -> dict:
    """Normalize bridge-layout traces (``traces/<condition>/<domain>/q###/task_outcome.json``)
    into ``results.json`` + a denominator-preserving ``result_index.jsonl``. Best-effort:
    standard-path runs keep their artifacts inside the external runner's own output tree,
    so for those this records sidecar pointers only. Official scoring stays external."""
    run_dir = pathlib.Path(run_dir)
    traces = run_dir / "traces"
    conditions: dict[str, dict] = {}
    ledger_rows: list[dict] = []
    # Denominator preservation: a requested question whose task_outcome.json never
    # appeared must surface as an explicit missing row, not silently vanish —
    # INCLUDING when a whole planned condition/phase directory is absent (runner
    # died before creating it). Requested ids and planned bridge phases come from
    # this run's own manifest (absent for foreign dirs -> best-effort as before).
    expected_ids: list[str] = []
    expected_conditions: list[str] = []
    solve_model, withheld_tools, experiment = "", [], None
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_ids = [str(x) for x in (manifest.get("requested_task_ids") or [])]
            extra = manifest.get("extra") or {}
            phases = str(extra.get("phases") or "")
            solve_model = bare_model(extra.get("solve_model") or "")
            experiment = extra.get("experiment")  # absent from a launch recorded before experiments were named
            withheld_tools = next((block[DISABLED_TOOLS_KEY]["declared"] for block in (extra.get("fidelity") or {}).values()
                                   if isinstance(block, dict) and DISABLED_TOOLS_KEY in block), [])
            expected_conditions = [ph.strip() for ph in phases.split(",") if ph.strip()]
        except (OSError, ValueError):
            expected_ids, expected_conditions = [], []
    found_condition_names: list[str] = (
        sorted(p.name for p in traces.iterdir() if p.is_dir()) if traces.is_dir() else []
    )
    if not found_condition_names and not expected_conditions and expected_ids:
        # Standard-path run (no bridge trace conditions at all): the external
        # runner keeps per-question artifacts in its OWN output tree, so this
        # ledger can only assert the request — one explicit pointer row per
        # requested run keeps the denominator instead of an empty file.
        for expected in expected_ids:
            domain, _, rest = expected.partition(":")
            ledger_rows.append({
                "benchmark": "continual_learning",
                "condition": "standard",
                "domain": domain,
                "instance_index": None,
                "instance_id": rest or expected,
                "reward": None,
                "success": None,
                "ouroboros_status": "external_runner_sidecar_only",
                "runtime_outcome": {"available": False},
                "cost_usd": None,
            })
    # By (domain, question): the numbers of two domains overlap.
    arrived: dict[str, dict[tuple[str, str], float | None]] = {}
    for cond_name in sorted(set(found_condition_names) | set(expected_conditions)):
        cond_dir = traces / cond_name
        rewards = arrived[cond_name] = {}
        missing_indices: list[int] = []
        costs: list[float] = []
        auto_resolved: list[int | None] = []
        if cond_dir.is_dir():
            for outcome_path in sorted(cond_dir.glob("*/q*/task_outcome.json")):
                try:
                    row = json.loads(outcome_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    row = {}
                idx = row.get("instance_index")
                idx = int(idx) if isinstance(idx, (int, float)) else None
                reward = row.get("reward") if isinstance(row.get("reward"), (int, float)) else None
                if idx is not None and reward is None:
                    missing_indices.append(idx)
                if isinstance(row.get("cost_usd"), (int, float)):
                    costs.append(float(row["cost_usd"]))
                domain = str(row.get("domain") or outcome_path.parent.parent.name)
                qid = outcome_path.parent.name
                rewards[domain, qid] = reward
                if str(row.get("ouroboros_status") or "") == AUTO_RESOLVED_STATUS:
                    auto_resolved.append(idx)
                ledger_rows.append({
                    "benchmark": "continual_learning",
                    "condition": cond_name,
                    "domain": domain,
                    "instance_index": idx,
                    "instance_id": qid,
                    "reward": reward,
                    "success": row.get("success"),
                    "ouroboros_status": str(row.get("ouroboros_status") or ""),
                    "cost_usd": row.get("cost_usd"),
                    # The RUNTIME's own terminal reason, written by operator patch
                    # clb_multi_instance_outcomes.v6746. `ouroboros_status` cannot carry
                    # it: a question the per-task USD rail truncated says "failed" exactly
                    # like a genuinely wrong answer. Rows written before that patch carry
                    # no such key, so the gap is STATED rather than assumed absent.
                    "runtime_outcome": (row.get("runtime_outcome")
                                        if isinstance(row.get("runtime_outcome"), dict)
                                        else {"available": False}),
                    # What the task's own record proves, whatever the adapter was asked to do.
                    "task_receipt": task_receipt(read_object(outcome_path.parent / "ouroboros_task_final.json"),
                                                 model=solve_model, withheld_tools=withheld_tools, no_web=True),
                })
        for expected in expected_ids:
            domain, _, qid = expected.partition(":")
            if qid and (domain, qid) not in rewards:
                ledger_rows.append({
                    "benchmark": "continual_learning",
                    "condition": cond_name,
                    "domain": domain,
                    "instance_index": None,
                    "instance_id": qid,
                    "reward": None,
                    "success": None,
                    "ouroboros_status": "missing_outcome",
                    "cost_usd": None,
                    "runtime_outcome": {"available": False},
                })
        scored = [r for r in rewards.values() if r is not None]
        conditions[cond_name] = {
            "n_outcomes": len(rewards),
            "n_scored": len(scored),
            "missing_reward_indices": sorted(missing_indices),
            "cost_usd": round(sum(costs), 2) if costs else None,
            # Instances the bridge recovered from the shim's full instance_outcomes list
            # because ONE task.step() closed several at once — officially scored, but the
            # agent never had its own turn on them (see METHODOLOGY §4a). Disclose this
            # count next to any mean; it is also why n_outcomes can exceed the requested
            # --num-instances window.
            "n_auto_resolved_no_agent_turn": len(auto_resolved),
            "auto_resolved_no_agent_turn_indices": sorted(i for i in auto_resolved if i is not None),
        }
    # Every condition is assigned the same questions; a folder without a manifest shows them only by what arrived.
    assigned = {(domain, qid) for domain, _, qid in (expected.partition(":") for expected in expected_ids) if qid}
    assigned = assigned or {question for rewards in arrived.values() for question in rewards}
    for cond_name, rewards in arrived.items():
        # A stateful sequence can close questions beyond the requested window; their official scores count too.
        questions = assigned | set(rewards)
        conditions[cond_name].update({
            "n_assigned": len(questions),
            "mean_reward": _mean(rewards, questions),
            # A diagnostic: it rises when the questions a run failed never arrive.
            "mean_reward_of_scored": _mean(rewards, {question for question in rewards if rewards[question] is not None}),
        })

    def _effect(name: str, baseline: str) -> float | None:
        """The difference on the assigned questions alone, so both conditions stand on the same ones."""
        means = [_mean(arrived.get(condition, {}), assigned) for condition in (name, baseline)]
        return None if None in means else round(means[0] - means[1], 4)

    results = {
        "schema": "ouroboros.benchmark.clbench_results.v1",
        "run_root": str(run_dir),
        "experiment": experiment,
        "conditions": conditions,
        # stateful_noevo - stateless == the memory-driven continual-learning gain.
        "memory_effect": _effect("stateful_noevo", "stateless"),
        "evolution_effect": _effect("stateful_evo", "stateful_noevo"),
        "runner_sidecars": sorted(
            str(p.relative_to(run_dir)) for p in (run_dir / "runner_state").glob("cl_bench/*/run_manifest.json")
        ) if (run_dir / "runner_state").is_dir() else [],
        "scoring_note": ("raw per-instance rewards; the RANKED leaderboard metric (normalized_reward_mean vs the "
                         "fixed cross-system stateless gpt-5.4 baseline) is computed only by the external runner's "
                         "official analysis scripts"),
    }
    write_json(run_dir / "results.json", results)
    ledger_path = run_dir / "result_index.jsonl"
    ledger_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ledger_rows), encoding="utf-8")
    return results
