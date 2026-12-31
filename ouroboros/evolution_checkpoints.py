"""Append-only checkpoints for evolution progress and later eval curves."""

from __future__ import annotations

import hashlib
import logging
import pathlib
from typing import Any, Dict, Optional

from ouroboros import work_domain
from ouroboros.evolution_fingerprint import canonical_objective_fingerprint
from ouroboros.outcomes import AWAITING_PROJECTION, normalize_outcome_axes
from ouroboros.utils import append_jsonl, utc_now_iso


log = logging.getLogger(__name__)

CHECKPOINTS_REL = pathlib.Path("state") / "evolution_checkpoints.jsonl"
# What the normalizer fills in for a cycle that brought no axes. Both writers store it, so it is a gap, not a finding.
_UNRECORDED_AXES = normalize_outcome_axes({})


def own_objective(fingerprint: Any, *texts: Any) -> str:
    """The first text that is the objective a cycle started with, by its ``objective_fp``; "" when none is. A campaign
    can take a new objective while a cycle runs, so its current text alone does not name that cycle's work. A record
    without a fingerprint is taken at its word."""
    return next((str(text) for text in texts if text
                 and (not fingerprint or canonical_objective_fingerprint(str(text)) == fingerprint)), "")


def _said(value: Any, note: Any = "") -> str:
    return f"{value or 'not recorded'}{f' ({note})' if note else ''}"


def _commit_review(cycle: Dict[str, Any]) -> str:
    """The reviewers' own answer and the version it is about, then the author's decision, which never stands for it. A
    bare ``passed`` proves no review: old rows hold it for every commit."""
    author = cycle["author_disposition"] if isinstance(cycle.get("author_disposition"), dict) else {}
    delta = author["subject_delta"] if isinstance(author.get("subject_delta"), dict) else {}
    status, decided = str(cycle.get("triad_scope_status") or ""), author.get("disposition")
    answer, note = author.get("reviewer_signal"), {
        "same": "of the committed version", "different": "of another version, not the committed one",
    }.get(delta.get("relation"), "not known to be of the committed version")
    if not answer:
        answer = "" if status in {"pending", "unknown", "passed", "author_continued"} else status
        note = "a bare 'passed' proves no review" if status == "passed" else ""
    went_on = f"; author continued{f' (disposition: {decided})' if decided else ''}"
    return _said(answer, note) + (went_on if decided or status == "author_continued" else "")


def _run_facts(row: Dict[str, Any]) -> str:
    """How a row says the run ended, its goal with who judged it and its result review; "" when it brought no axes. An
    old ``result_status`` tells of the run alone."""
    axes = normalize_outcome_axes(row)
    if axes == _UNRECORDED_AXES:
        return ""
    execution, goal, review = axes["execution"], axes["objective"], axes["review"]
    run, judge = f"execution: {_said(execution.get('status'), execution.get('reason_code'))}", goal.get("source")
    if judge == "legacy_normalizer":
        return f"{run}; goal and result review: not recorded"
    over = review["author_finish_over"] if isinstance(review.get("author_finish_over"), dict) else {}
    finish = " ".join(str(over[key]) for key in ("kind", "verdict") if over.get(key))
    return "; ".join([
        run,
        "goal: " + _said(_said(goal.get("status")) + (f" by {judge}" if judge and judge != "none" else ""),
                         goal.get("reason") or goal.get("outcome_tier")),
        "result review: " + _said("pending when recorded" if review.get("status") == AWAITING_PROJECTION
                                  else review.get("status"), finish and f"author finish: {finish}"),
    ])


def cycle_facts(cycle: Dict[str, Any]) -> str:
    """A folded cycle's record in one line, each fact apart and as last recorded: what became of its code, its commit
    review, how the run ended, its goal, its result review. None stands for another: an adopted commit does not say
    the goal was met, a goal can be met without a commit, and ``author_acceptance`` is the author's own finish, never
    a reviewer's pass. What the record does not hold is said to be not recorded."""
    sha, outcome = str(cycle.get("commit_sha") or "")[:10], str(cycle.get("cycle_outcome") or "")
    fate = {"absorbed": "adopted by a later start", "waiting_for_restart": "no start had adopted it when last recorded",
            "abandoned": _said("given up", cycle.get("abandoned_reason")), "no_op": "",
            "owner_stopped": "stopped by the owner"}.get(outcome, outcome or "outcome not recorded")
    return "; ".join([
        (f"commit {sha}" if sha else "no commit recorded") + (f": {fate}" if fate else ""),
        *([f"commit review: {_commit_review(cycle)}"] if sha else []),
        cycle.get("run") or "execution, goal and result review: not recorded",
    ])


def fold_cycle_row(cycle: Dict[str, Any], row: Dict[str, Any]) -> None:
    """Join one row into its cycle's record, in whatever order the rows come. The task-done row tells of the run and
    holds its transaction. A ``cycle_outcome`` tag tells what a start decided about the code, and there it wins; of
    the rest it only fills a gap, because its axes can be the normalizer's defaults."""
    tag = str(row.get("kind") or "") == "cycle_outcome"
    code = row if tag else row.get("transaction") if isinstance(row.get("transaction"), dict) else {}
    for key in ("cycle_outcome", "abandoned_reason", "commit_sha", "triad_scope_status", "author_disposition",
                "objective_fp"):
        if code.get(key) and (tag or not cycle.get(key)):
            cycle[key] = code[key]
    told, kept = (code.get("objective"), row.get("campaign_objective")), cycle.get("objective")
    cycle["objective"] = own_objective(cycle.get("objective_fp"), *((kept, *told) if tag else (*told, kept)))
    run = _run_facts(row)
    if run and not (tag and cycle.get("run")):
        cycle["run"] = run


def _sha_file(path: pathlib.Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception:
        return ""


def _git_value(repo_dir: pathlib.Path, args: list[str]) -> str:
    try:
        proc = work_domain.run(["git", *args], cwd=str(repo_dir), capture_output=True, text=True, timeout=5)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def append_cycle_outcome_checkpoint(
    drive_root: pathlib.Path,
    *,
    campaign: Dict[str, Any] | None = None,
    transaction: Dict[str, Any] | None = None,
    source: str = "",
    backlog_id: str = "",
) -> None:
    """Tag the ledger when a cycle outcome is decided AFTER task-done.

    A commit-bearing cycle is recorded ``waiting_for_restart`` at task-done;
    the absorbed/abandoned resolution lands later (restart verification or
    boot reconcile) and previously never reached this ledger — the solve-
    capability history could not tell which objectives actually got absorbed.
    Append-only and schema-additive (``kind="cycle_outcome"``); join key with
    the task-done row is ``task_id``. ``campaign_objective`` in both is the
    cycle's own, "" once the record no longer has its text (``own_objective``).
    """
    tx = transaction if isinstance(transaction, dict) else {}
    entry = {
        "schema_version": 1,
        "kind": "cycle_outcome",
        "ts": utc_now_iso(),
        "source": str(source or ""),
        "task_id": str(tx.get("task_id") or ""),
        "campaign_id": str((campaign or {}).get("id") or tx.get("campaign_id") or ""),
        "campaign_objective": own_objective(
            tx.get("objective_fp"), tx.get("objective"), (campaign or {}).get("objective")),
        "objective_fp": str(tx.get("objective_fp") or ""),
        "backlog_id": str(backlog_id or ""),
        "cycle_outcome": str(tx.get("cycle_outcome") or ""),
        "abandoned_reason": str(tx.get("abandoned_reason") or ""),
        "commit_sha": str(tx.get("commit_sha") or ""),
        "outcome_axes": normalize_outcome_axes({"outcome_axes": tx.get("outcome_axes") or {}}),
    }
    append_jsonl(pathlib.Path(drive_root) / CHECKPOINTS_REL, entry)


def append_cycle_outcome_tag(
    drive_root: pathlib.Path, *, campaign: Any, transaction: Any,
    source: str, backlog_id: str,
) -> None:
    """Append a resolution tag without letting a ledger failure break the boot.

    The tag is written after the campaign transition that decided the outcome,
    so it can never be part of that transition's atomic write; failing the
    caller here would trade an under-reported digest for a broken restart path.
    Invariant the callers keep: the campaign resolution and this tag are ONE
    critical section under ``locks/state.lock`` (both the boot reconcile and the
    marker restart-verify path append the tag before releasing it), and the
    repair-side reader ``backfill_missing_cycle_outcomes`` takes the same lock —
    so a concurrent booter never sees a resolved campaign whose tag is still
    pending. What a crash inside that section loses, the backfill re-derives.
    """
    try:
        append_cycle_outcome_checkpoint(
            drive_root, campaign=campaign, transaction=transaction,
            source=source, backlog_id=backlog_id,
        )
    except Exception:
        log.debug("Failed to append %s cycle-outcome checkpoint", source, exc_info=True)


def checkpoint_lines(drive_root: pathlib.Path) -> list[str]:
    """One capture for both chooser views. Unicode line separators inside an objective are JSON data."""
    try:
        text = (pathlib.Path(drive_root) / CHECKPOINTS_REL).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return text.removesuffix("\n").split("\n") if text else []


def backfill_missing_cycle_outcomes(
    drive_root: pathlib.Path, campaign: Dict[str, Any] | None,
) -> int:
    """Re-derive the cycle-outcome rows a crash lost, and return how many landed.

    The campaign write that resolves a cycle and this ledger's append are NOT
    one atomic write: a crash between them leaves a campaign that says
    ``absorbed`` with no row, and the digest under-reports that cycle forever.
    The resolved transaction itself carries every field the row needs, so the
    row is derivable — this replays the missing ones at boot. Idempotent: a
    task that already has a ``cycle_outcome`` row is skipped, and only
    commit-bearing resolutions (the ones the two crash windows can strand) are
    replayed. ``backlog_id`` is not recoverable after the fact and is left
    empty, exactly as the abandoned path already writes it. Never raises.
    The scan-then-append is only dedupe-safe under ``locks/state.lock`` — the
    lock the resolution writers hold across campaign write + tag — so the boot
    caller (``verify_restart``) runs it there and skips it, rather than running
    it unlocked, when the lock is unavailable.
    """
    import json as _json

    written = 0
    try:
        history = (campaign or {}).get("transaction_history") or []
        pending = {
            str(tx.get("task_id")): tx
            for tx in history
            if isinstance(tx, dict)
            and str(tx.get("task_id") or "")
            and str(tx.get("commit_sha") or "").strip()
            and str(tx.get("cycle_outcome") or "") in {"absorbed", "abandoned"}
        }
        if not pending:
            return 0
        for line in checkpoint_lines(drive_root):
            try:
                row = _json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict) and str(row.get("kind") or "") == "cycle_outcome":
                pending.pop(str(row.get("task_id") or ""), None)
        for tx in pending.values():
            append_cycle_outcome_checkpoint(
                drive_root, campaign=campaign, transaction=tx,
                source="boot_backfill", backlog_id="",
            )
            written += 1
    except Exception:
        log.debug("Failed to backfill cycle-outcome checkpoints", exc_info=True)
    return written


def build_solve_capability_digest(
    drive_root: pathlib.Path, *, max_entries: int = 200, whole_objectives: bool = False, max_chars: int = 0,
    lines: Optional[list[str]] = None,
) -> str:
    """The newest cycles of the ledger as evidence for the next choice, with their rounds and cost.

    Joins task-done checkpoints with later ``cycle_outcome`` tags per task and lists the cycles in one order,
    newest first, so no class of outcome crowds out another. Returns "" when there is no usable history.
    ``whole_objectives`` renders each objective whole (the post-task chooser); otherwise an objective over 110
    characters is cut under an explicit marker (the evolution cycle's task text). Past ``max_chars`` the oldest
    listed cycles drop out whole, so what is listed keeps all its facts.
    """
    import json as _json

    try:
        all_lines = checkpoint_lines(drive_root) if lines is None else lines
    except (OSError, UnicodeError):
        return ""
    omitted_lines = max(0, len(all_lines) - max_entries)
    by_task: Dict[str, Dict[str, Any]] = {}  # in the order the cycles first appear
    for line in all_lines[-max_entries:]:
        try:
            row = _json.loads(line)
        except Exception:
            continue
        task_id = str(row.get("task_id") or "") if isinstance(row, dict) else ""
        if not task_id:
            continue
        info = by_task.setdefault(task_id, {})
        fold_cycle_row(info, row)
        if str(row.get("kind") or "") != "cycle_outcome":
            info["rounds"] = row.get("rounds")
            info["cost_accounting_status"] = str(row.get("cost_accounting_status") or "available")
            try:
                info["cost_usd"] = float(row.get("cost_usd")) if row.get("cost_usd") is not None else None
            except (TypeError, ValueError, OverflowError):
                info["cost_accounting_status"] = "unavailable"
    if not by_task:
        return ""

    counts: Dict[str, int] = {}
    shown: list[str] = []
    for task_id, info in reversed(list(by_task.items())):  # newest first
        outcome = str(info.get("cycle_outcome") or "unknown")
        counts[outcome] = counts.get(outcome, 0) + 1
        if len(shown) >= 12:
            continue
        objective = str(info.get("objective") or "").strip().replace("\n", " ") or "(objective unknown)"
        if len(objective) > 110 and not whole_objectives:
            # Explicit omission marker (no silent [:N] of cognitive artifacts);
            # the full objective stays in the ledger row.
            objective = objective[:110] + " …[truncated; full objective in the ledger]"
        facts = [f"task {task_id}", cycle_facts(info)]
        if info.get("rounds"):
            facts.append(f"rounds={info['rounds']}")
        if info.get("cost_accounting_status") == "unavailable":
            facts.append("cost=unavailable")
        elif info.get("cost_usd"):
            facts.append(f"cost=${info['cost_usd']:.2f}")
        shown.append(f"- {outcome.upper()}: {objective}\n  {'; '.join(facts)}")
    summary = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
    parts = [f"Last recorded outcomes of {len(by_task)} recent cycles in {CHECKPOINTS_REL.as_posix()}: {summary}."]
    if omitted_lines:
        # P1: no silent truncation of cognitive history — disclose the window.
        parts.append(
            f"[OMISSION NOTE: digest covers the newest {max_entries} ledger rows; "
            f"{omitted_lines} older rows omitted — full history in the ledger]"
        )
    while True:
        text = "\n".join([
            *parts, f"The newest {len(shown)} of them. An adopted commit does not say that the goal was met, a goal "
            "can be met without a commit, and author_acceptance is the author's own finish, never a reviewer's pass:",
            *shown])
        if not max_chars or len(text) <= max_chars or not shown:
            return text
        shown.pop()


def append_evolution_checkpoint(
    drive_root: pathlib.Path,
    repo_dir: pathlib.Path,
    *,
    task_id: str,
    campaign: Dict[str, Any] | None = None,
    outcome_axes: Dict[str, Any] | None = None,
    cost_usd: Optional[float] = 0.0,
    cost_accounting_status: str = "available",
    rounds: int = 0,
    transaction: Dict[str, Any] | None = None,
) -> None:
    """Persist a lightweight checkpoint after an evolution cycle."""
    memory = pathlib.Path(drive_root) / "memory"
    tx = transaction if isinstance(transaction, dict) else {}
    entry = {
        "schema_version": 1,
        "ts": utc_now_iso(),
        "task_id": str(task_id or ""),
        "campaign_id": str((campaign or {}).get("id") or ""),
        "campaign_objective": own_objective(
            tx.get("objective_fp"), tx.get("objective"), (campaign or {}).get("objective")),
        "git_sha": _git_value(pathlib.Path(repo_dir), ["rev-parse", "HEAD"]),
        "git_branch": _git_value(pathlib.Path(repo_dir), ["rev-parse", "--abbrev-ref", "HEAD"]),
        "identity_sha256": _sha_file(memory / "identity.md"),
        "scratchpad_sha256": _sha_file(memory / "scratchpad.md"),
        "knowledge_index_sha256": _sha_file(memory / "knowledge" / "index-full.md"),
        "outcome_axes": normalize_outcome_axes({"outcome_axes": outcome_axes or {}}),
        "cost_usd": (
            float(cost_usd) if cost_accounting_status == "available" and cost_usd is not None
            else None
        ),
        "cost_accounting_status": (
            "available" if cost_accounting_status == "available" and cost_usd is not None
            else "unavailable"
        ),
        "rounds": int(rounds or 0),
    }
    if tx:
        entry["transaction"] = dict(tx)
    append_jsonl(pathlib.Path(drive_root) / CHECKPOINTS_REL, entry)
