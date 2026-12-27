"""ProgramBench adapter schemas."""

from __future__ import annotations

from typing import Any

from devtools.benchmarks.common.run_profile import with_no_web_tools

# Official ProgramBench per-task budget (6h). Flows through the task body's
# ``timeout_sec`` (the gateway turns it into ``deadline_at``), not the contract.
PROGRAMBENCH_TIMEOUT_SEC = 21600.0


def programbench_budget_profile() -> dict[str, Any]:
    """Budget metadata normalized by the gateway; the actual clock comes from ``timeout_sec``."""
    return {
        # No in-task cost stop for ProgramBench runs (owner decision, v6.56.0):
        # the 6h deadline and the run's own key/budget caps own the bounds;
        # cost milestones stay informational against the start snapshot.
        "cost_hard_stop_pct": 0,
        # Retained metadata. Result review uses the server's review settings.
        "improvement_policy": "fixed",
        "max_improvement_passes": 6,
        # 0-100 percentage of the total budget kept for finalization
        # (15% of 6h ≈ the last ~54 minutes).
        "reserve_finalization_pct": 15,
        # stall_rounds_threshold was removed with the 7.0 ABI window (Q10=A):
        # it was normalized into the contract but never consumed by the runtime.
    }


def protected_reference_policy(paths: list[str]) -> dict[str, Any]:
    clean = [str(path) for path in paths if str(path or "").strip()]
    return {
        "protected_artifacts": [
            {
                "id": "programbench_reference",
                "role": "black_box_reference",
                "paths": clean,
                "allow": ["execute"],
                "deny": [
                    "read_bytes",
                    "copy",
                    "hash",
                    "static_introspection",
                    "dynamic_trace",
                    "debug",
                ],
            }
        ]
    }


def task_body(
    *,
    description: str,
    workspace_root: str,
    executor_ref: dict[str, Any],
    protected_paths: list[str],
    task_id: str = "",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "description": description,
        "workspace_root": workspace_root,
        "workspace_mode": "external",
        "memory_mode": "empty",
        "allowed_resources": {"web": False, "network": False, "internet": False},
        "resource_policy": protected_reference_policy(protected_paths),
        "executor_ref": executor_ref,
        # House rule: benches measure the single-model Ouroboros harness, so the
        # external coding-agent gateway is withheld from the solve task (operator 2026-07-23:
        # subagents=0). The cleanroom forbids the web, so every tool that reads a page or could
        # install a skill that does is withheld by name as well: ``allowed_resources`` above
        # refuses such a call, this keeps the tool out of the task altogether and lets the
        # task's own record prove it. Tool admission only; the container's ``--network none``
        # is what closes a shell command's egress.
        "disabled_tools": with_no_web_tools(["claude_code_edit", "schedule_subagent"]).split(","),
        "actor_id": "programbench",
        "source": "programbench",
        # Advisory Observable Acceptance Claims (task-general vocabulary; the
        # deliberately GENERAL wording steers verification toward broadening
        # behavioral coverage without naming any benchmark-specific oracle).
        "acceptance_claims": [
            {
                "id": "behavioral_equivalence",
                "claim": (
                    "The built deliverable reproduces the provided reference executable's "
                    "observable behavior; a diff against that reference is an independent "
                    "oracle available in this environment."
                ),
                "surface": "differential runs of the deliverable vs the provided reference executable",
                "support": (
                    "verification receipts from differential probe passes; aim verification at "
                    "EXPANDING behavioral coverage (flags, boundaries, error paths), not at "
                    "repeating already-green probes"
                ),
                "priority": "must",
            },
        ],
        "metadata": {
            "source": "programbench",
            # POST /api/tasks accepts no top-level task_contract field;
            # metadata.budget_profile is the supported wiring — build_task_contract()
            # normalizes it additively into task_contract.budget_profile.
            "budget_profile": programbench_budget_profile(),
        },
    }
    if task_id:
        body["task_id"] = task_id
    return body
