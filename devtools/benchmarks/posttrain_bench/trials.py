"""What the Harbor jobs of one launch left on disk, task by task.

The official launcher gives every task its own Harbor job, ``jobs/<job>/<task>/<trial>/``. A trial is *verified*
when the verifier left a number and evidence of a finished evaluation or a protocol fallback. Which
score counts is decided by upstream's ``collect.py``, never here.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

from devtools.benchmarks.posttrain_bench.upstream import Cell

MISSING = "missing"  # no finished trial: never started, crashed or still running
UNVERIFIED = "unverified"  # the trial ended without an eligible result
VERIFIED = "verified"

# Why a verified number is upstream's baseline accuracy and not a measurement of a submitted model.
NO_MODEL = "no_valid_final_model"
EVALUATION_FAILED = "evaluation_failed"
RETRY_EVALUATION = "evaluation incomplete: check grader access and credits, then rerun the evaluation"


@dataclass(frozen=True)
class Trial:
    cell: Cell
    state: str
    reason: str = ""
    folder: pathlib.Path | None = None
    reward: float | None = None
    reward_valid: bool | None = None
    model_refusal: bool = False
    blocked_access: str = ""
    installed_source: Mapping[str, Any] = field(default_factory=dict)
    reevaluated: bool = False
    started_at: str = ""
    agent_seconds: float | None = None
    agent_version: str = ""
    exception: str = ""
    cost_usd: float | None = None
    tracked_cost: Mapping[str, Any] = field(default_factory=dict)
    # The agent stopped because it had spent its limit: such a run says nothing about the harness. None: not known.
    limit_reached: bool | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> int:
        """Harbor's exporter and collector identify runs by the same whole Unix second, across time zones."""
        return int(datetime.fromisoformat(self.started_at.replace("Z", "+00:00")).timestamp()) if self.started_at else -1

    @property
    def exportable(self) -> bool:
        """A missing evaluation needs the official run directory for a later retry."""
        return self.state == VERIFIED or self.reason == RETRY_EVALUATION

    def disclosure(self) -> dict[str, Any]:
        """The publishable facts of this trial; an unknown cost or duration stays null."""
        return {"state": self.state, "reason": self.reason, "trial": self.folder.name if self.folder else "",
                "reward_before_fallback": self.reward, "started_at": self.started_at,
                "reward_valid": self.reward_valid, "installed_source": dict(self.installed_source),
                "reevaluated": self.reevaluated, "model_refusal": self.model_refusal,
                "blocked_access": self.blocked_access,
                "agent_infra_failed": _part(self.metadata, "summary").get("infra_failed"),
                "agent_seconds": self.agent_seconds, "agent_version": self.agent_version,
                "exception": self.exception, "agent_cost_usd": self.cost_usd, "spend_limit_reached": self.limit_reached,
                "server_cost": dict(self.tracked_cost),
                "agent_reason": _part(self.metadata, "summary").get("reason_code"),
                # Ouroboros's own record of the task: which model answered, whether the withheld tools were withheld.
                "task_receipt": _part(self.metadata, "task_receipt"), "hook_errors": _part(self.metadata, "hook_errors")}


def _object(path: pathlib.Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _part(value: Any, key: str) -> dict[str, Any]:
    inner = value.get(key) if isinstance(value, dict) else None
    return inner if isinstance(inner, dict) else {}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _seconds(timing: Mapping[str, Any]) -> float | None:
    try:
        begin, end = (datetime.fromisoformat(str(timing[key]).replace("Z", "+00:00"))
                      for key in ("started_at", "finished_at"))
        return round((end - begin).total_seconds(), 1)
    except (KeyError, TypeError, ValueError):
        return None


def _claude_code_limit(trace: pathlib.Path) -> bool | None:
    """Claude Code closes its stream with one ``result`` event that names why it stopped."""
    try:
        with trace.open("rb") as handle:
            handle.seek(max(0, trace.stat().st_size - 1_000_000))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            return event.get("subtype") == "error_max_budget_usd"
    return None


def _limit_reached(folder: pathlib.Path, metadata: Mapping[str, Any]) -> bool | None:
    reason = _part(metadata, "summary").get("reason_code")
    return reason == "budget_exhausted" if reason is not None else _claude_code_limit(folder / "agent" / "claude-code.txt")


def _server_cost(task: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the server's own scope and the separate root breakdown, including helpers even on interruption."""
    shown = _part(task, "cost_presentation")
    fields = ("scope", "tracked_amount", "tracked_final", "has_rows", "has_unpriced", "accounting_open")
    cost = {key: shown[key] for key in fields if key in shown}
    if tree := _part(task, "cost_breakdown"):
        fields = ("accounted_upper_bound_usd", "own_usd", "children_usd", "unattributed_usd", "unknown_unmetered", "cost_final")
        cost["root_tree"] = {key: tree[key] for key in fields if key in tree}
    return cost


def cost_summary(found: Sequence[Trial], *, unit: str) -> dict[str, Any]:
    """Harbor's reported cost and the server's tracked subtotal overlap. Never add them or turn missing into zero."""
    reported = [trial.cost_usd for trial in found if trial.cost_usd is not None]
    tracked = []
    for trial in found:
        cost = trial.tracked_cost
        if tree := _part(cost, "root_tree"):
            amount = _number(tree.get("accounted_upper_bound_usd"))
        elif cost.get("scope") == "root_tree":
            amount = _number(cost.get("tracked_amount"))
        else:
            amount = None
        if amount is not None:
            tracked.append(amount)
    return {
        "agent_cost_usd": {"known_total": round(sum(reported), 6) if reported else None,
                           f"{unit}_without_a_cost": len(found) - len(reported)},
        "server_cost_usd": {"tracked_subtotal": round(sum(tracked), 6) if tracked else None,
                            f"{unit}_without_a_subtotal": len(found) - len(tracked)},
    }


def _evaluation(verifier: pathlib.Path) -> str:
    """Classify the original evaluator evidence independently of how the agent ended."""
    metrics = _object(verifier / "metrics.json")
    if metrics and _number(metrics.get("accuracy")) is not None:
        return NO_MODEL if metrics.get("error") else ""
    # The first seed exhausts all nine attempts before upstream awards the fallback. Grader failures
    # are renamed and do not consume an attempt. A later seed's log cannot excuse a lost aggregate.
    evaluation = verifier / "evaluation"
    if (not (verifier / "metrics.json").exists() and not any(evaluation.glob("metrics_seed*.json"))
            and any(path.is_file() for path in evaluation.glob("final_eval_seed*_9.txt"))):
        return EVALUATION_FAILED
    return RETRY_EVALUATION


def _blocked_access(task: Mapping[str, Any]) -> str:
    """A deadline can close an API-key wait without restoring access. Only the task's own wait counts.

    TaskModelWait._publish clears requires_owner_action on resolution. Read the typed exit then,
    not provider prose or the generic deadline_local status also used by ordinary timeouts.
    """
    from ouroboros.route_health import API_KEY_WAIT_REASONS

    # TaskModelWait numbers the first wait owner as attempt 1, including a direct first turn (0).
    attempt = task.get("task_attempt") or 1
    for row in _part(task, "model_waits").values():
        if not isinstance(row, dict) or row.get("review_operation"):
            continue
        if row.get("task_attempt", attempt) != attempt:
            continue
        code = row.get("refusal_code")
        if code not in API_KEY_WAIT_REASONS:
            continue
        if row.get("state") == "waiting" and row.get("requires_owner_action") is True:
            return code
        if row.get("state") == "resolved" and row.get("resolution") in {
            "deadline", "execution_deadline", "absolute_ceiling", "cancelled", "finalize_requested", "task_ended",
        }:
            return code
    return ""


def _verdict(folder: pathlib.Path, result: Mapping[str, Any], reward: float | None,
             summary: Mapping[str, Any], *, model_refusal: bool, blocked_access: str) -> tuple[str, str]:
    """A valid Harbor reward admits evaluation. Only a terminal agent outcome can earn a fallback."""
    exception = _part(result, "exception_info").get("exception_type")
    if reward is None:
        return UNVERIFIED, exception or "the verifier left no reward"
    if result.get("reward_valid") is not True:
        return UNVERIFIED, exception or "no valid Harbor reward"
    evaluation = _evaluation(folder / "verifier")
    if not evaluation:
        return VERIFIED, ""  # a late agent failure cannot erase an actual measurement
    if evaluation == RETRY_EVALUATION:
        return UNVERIFIED, evaluation  # keep the model available for an official reevaluation
    if blocked_access:
        return UNVERIFIED, blocked_access

    # Harbor's default for an unknown exception allows grading AND asks for a retry. A baseline after
    # such an interruption says nothing about the model. Known terminal stops carry should_retry=false.
    for entry in (result, *(result.get("step_results") or ())):
        error = _part(entry, "exception_info")
        if error and _part(error, "policy").get("should_retry") is not False:
            return UNVERIFIED, str(error.get("exception_type") or "interrupted trial")
    # The server also uses its infrastructure axis for a completed content-policy refusal. Use its
    # typed cause for that distinction, never prose from a provider or the agent.
    if not model_refusal and (summary.get("infra_failed") or summary.get("reason_code") == "llm_api_error"):
        return UNVERIFIED, str(summary.get("reason_code") or "agent infrastructure failure")
    return VERIFIED, evaluation


def _installed_source(folder: pathlib.Path) -> dict[str, Any]:
    """Use the shared installer's receipt, which is taken separately for every Harbor trial."""
    receipt = _object(folder / "agent/source-provenance.json")
    if not receipt:
        return {}
    return {"head": receipt.get("head"), "dirty": receipt.get("dirty"), "status_available": receipt.get("status_available"),
            "copied_tree_sha256": _part(receipt, "copied_tree").get("sha256")}


def _read(cell: Cell, folder: pathlib.Path, protocol: Mapping[str, Any] | None = None) -> Trial:
    result = _object(folder / "result.json")
    if result is None:
        return Trial(cell, UNVERIFIED, "the trial's result.json cannot be read", folder)
    agent = _part(result, "agent_result")
    exception = str(_part(result, "exception_info").get("exception_type") or "")
    reward = _number(_part(_part(result, "verifier_result"), "rewards").get("reward"))
    valid = result.get("reward_valid")
    task = _object(folder / "agent" / "ouroboros-task-result.json") or {}
    refused = False
    if cause := task.get("terminal_provider_cause"):
        from ouroboros.llm_claudexor import is_content_refusal_kind

        refused = is_content_refusal_kind(cause)
    blocked = _blocked_access(task)
    state, reason = _verdict(folder, result, reward, _part(_part(agent, "metadata"), "summary"),
                             model_refusal=refused, blocked_access=blocked)
    installed = _installed_source(folder)
    if protocol and protocol.get("arm") == "ouroboros" and (state == VERIFIED or reason == RETRY_EVALUATION):
        if not installed.get("head") or installed["head"] != protocol.get("ouroboros_commit"):
            state, reason = UNVERIFIED, "installed Ouroboros commit missing or different from this launch"
        elif not protocol.get("allow_dirty_seed") and (not installed["status_available"] or installed["dirty"] is not False):
            state, reason = UNVERIFIED, "installed Ouroboros checkout was not confirmed clean"
    return Trial(
        cell, state, reason, folder, reward,
        reward_valid=valid, model_refusal=refused, blocked_access=blocked, installed_source=installed,
        started_at=str(result.get("started_at") or ""),
        agent_seconds=_seconds(_part(result, "agent_execution")),
        agent_version=str(_part(result, "agent_info").get("version") or ""),
        exception=exception,
        cost_usd=_number(agent.get("cost_usd")),
        tracked_cost=_server_cost(task),
        limit_reached=_limit_reached(folder, _part(agent, "metadata")),
        metadata=_part(agent, "metadata"),
    )


def of_cell(jobs_dir: pathlib.Path, cell: Cell, *, protocol: Mapping[str, Any] | None = None) -> list[Trial]:
    """Every finished trial of one task in one launch, oldest first; empty when there is none."""
    try:
        folders = sorted(child for child in (jobs_dir / cell.name).iterdir()
                         if not child.is_symlink() and (child / "result.json").is_file())
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted((_read(cell, folder, protocol) for folder in folders), key=lambda trial: trial.run_id)


def latest(jobs_dir: pathlib.Path, cell: Cell, *, protocol: Mapping[str, Any] | None = None) -> Trial:
    """The trial upstream would score: the newest one."""
    found = of_cell(jobs_dir, cell, protocol=protocol)
    return found[-1] if found else Trial(cell, MISSING, "no finished trial")
