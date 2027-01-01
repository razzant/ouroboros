"""The agent's rollback: a ``rollback_request`` the supervisor answers through the UI door (P4-S).

The tool never resets the checkout inside a worker. A confirmed call emits one
``rollback_request`` event bound to the commit its target resolves to (a tag is peeled to it); the supervisor runs the
Rollback button's own procedure on that commit (``gateway.control.rollback_through_door``: lock, stop every writer,
the authority switch intent or the restore, restart), named by the target asked for, so the other tasks are
interrupted at once and the facts the store holds are exported before an older tree runs. The tool answers
«requested». The preview names the full commit and asks for the confirmation with ``target=<that commit>``, so a ref
that moves between the two calls cannot change what is executed; a direct confirmed call stays authorized. The
preview and the answer say what Restore's dialog says: the effect on this computer's own engine (or that it could not
be checked), on the saved calls that version cannot read and on connected computers; the owner chose warning, never
refusal (07.12.2026).
"""

from __future__ import annotations

import logging
import pathlib
from typing import List, Tuple

from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)


def _git(repo_dir: pathlib.Path, *args: str) -> Tuple[int, str]:
    from ouroboros.git_observation import host_git_env, local_git_objects
    from ouroboros.work_domain import run  # a work repository's Git runs as the work domain

    with local_git_objects():
        result = run(["git", *args], cwd=repo_dir, env=host_git_env(), capture_output=True, text=True, timeout=10)
    return result.returncode, result.stdout.strip()


def _engine_impact(repo_dir: pathlib.Path, resolved: str) -> str:
    """What the target does to this computer's own engine (``update_impact.engine_impact``, the lines Restore's
    dialog says); "" when nothing changes for it, one line when the check itself failed (defect 10 of #6668:
    a failed check is said, never the empty text that reads as "nothing changes")."""
    try:
        from ouroboros.update_impact import engine_impact

        return "".join(f"  {line}\n" for line in engine_impact(repo_dir, resolved)["lines"])
    except Exception:
        return "  The effect on this computer's engine could not be checked.\n"


def _records_impact(repo_dir: pathlib.Path, resolved: str) -> str:
    """The saved calls the target cannot read (``update_impact.records_impact``); "" when it reads them all,
    one line when the check itself failed (defect 10 of #6668)."""
    try:
        from ouroboros.update_impact import records_impact

        return "".join(f"  {line}\n" for line in records_impact(repo_dir, resolved)["lines"])
    except Exception:
        return "  Whether the saved model calls can be read could not be checked.\n"


def _remote_impact(repo_dir: pathlib.Path, resolved: str) -> str:
    """The same report every code-changing door says in Main (``remote_engines.downgrade_report``), when the target
    does not know connected computers; "" otherwise, one line when the check itself failed (defect 10 of #6668)."""
    try:
        from ouroboros.remote_engines import downgrade_report, target_kinds

        return "".join(f"  {line}\n" for line in downgrade_report(target_kinds(repo_dir, resolved))["lines"])
    except Exception:
        return "  The effect on connected computers could not be checked.\n"


def _rollback_to_target(ctx: ToolContext, target: str, confirm: bool = False) -> str:
    """Preview the reset, or request it from the supervisor (the UI door's procedure)."""
    target = (target or "").strip()
    if not target:
        return "⚠️ ROLLBACK_ERROR: target parameter is required (tag name or commit SHA)."
    repo_dir = pathlib.Path(getattr(ctx, "serving_repo_dir", None) or ctx.repo_dir)  # rollback is of the RUNNING body
    try:
        rc, resolved = _git(repo_dir, "rev-parse", "--verify", f"{target}^{{commit}}")  # the commit a tag names
    except Exception as e:
        return f"⚠️ ROLLBACK_ERROR: git rev-parse failed: {e}"
    if rc != 0:
        return f"⚠️ ROLLBACK_ERROR: Cannot resolve '{target}' — not a valid tag or SHA."
    engine, remote = _engine_impact(repo_dir, resolved), _remote_impact(repo_dir, resolved)
    records = _records_impact(repo_dir, resolved)
    if not confirm:
        try:
            msg = _git(repo_dir, "log", "-1", "--format=%s", resolved)[1]
            head_sha = _git(repo_dir, "rev-parse", "HEAD")[1]
        except Exception:
            msg, head_sha = "(unknown)", "(unknown)"
        return (
            f"Will reset current branch to {target} ({resolved}):\n"
            f"  Target commit: {msg}\n"
            f"  Current HEAD:  {head_sha[:8]}\n\n"
            + (f"Claudexor on this computer after this change:\n{engine}\n" if engine else "")
            + (f"Saved model calls after this change:\n{records}\n" if records else "")
            + (f"Connected computers after this change:\n{remote}\n" if remote else "")
            + "A rescue snapshot of any uncommitted changes will be created first; every running task is "
            "interrupted and the server restarts.\n"
            f'To proceed with exactly this commit, call again with target="{resolved}" and confirm=true.'
        )
    queue = getattr(ctx, "event_queue", None)
    if queue is None:
        return "⚠️ ROLLBACK_ERROR: no supervisor is reachable from this context; use the UI Rollback button."
    try:
        queue.put_nowait({"type": "rollback_request", "target": target, "target_sha": resolved,
                          "reason": "agent_rollback_tool", "task_id": ctx.task_id, "ts": utc_now_iso()})
    except Exception as e:
        return f"⚠️ ROLLBACK_ERROR: the rollback request could not be queued: {e}"
    log.info("rollback_request emitted: %s (%s)", target, resolved[:8])
    return (f"✅ Rollback to {target} ({resolved[:8]}) requested. The supervisor stops every running task "
            "(this one included), restores the checkout — or records the authority switch an older tree needs "
            "and performs it at the restart exit — and restarts the server."
            + (f"\nClaudexor on this computer after this change:\n{engine}" if engine else "")
            + (f"\nSaved model calls after this change:\n{records}" if records else "")
            + (f"\nConnected computers after this change (also said in Main before the code changes):\n{remote}"
               if remote else ""))


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry("vcs_rollback", {
            "name": "vcs_rollback",
            "description": (
                "Roll Ouroboros's own running checkout (its current branch) back to a tag or commit SHA through "
                "the supervisor's Rollback procedure (the UI Restore button): every running task is interrupted, a rescue snapshot of "
                "uncommitted changes is created, the server restarts. "
                "Review-exempt mechanical recovery; the target's review status and compatibility are not guaranteed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Tag name or commit SHA to reset to",
                    },
                    "confirm": {
                        "type": "boolean",
                        "description": "Must be true to execute. Without it, shows a preview.",
                    },
                },
                "required": ["target", "confirm"],
            },
        }, _rollback_to_target, is_code_tool=True),
    ]
