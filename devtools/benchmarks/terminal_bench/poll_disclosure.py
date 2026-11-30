"""Read pre-final polling evidence from a Harbor trial's retained log."""

import json
from pathlib import Path

from devtools.benchmarks.common.run_roots import safe_join_under


def harness_poll_suspect(job_dir: Path, trial: str) -> bool:
    suspect = False
    try:
        log_path = safe_join_under(job_dir, trial, "agent", "ouroboros-run.jsonl")
        with log_path.open(encoding="utf-8", errors="replace") as rows:
            for line in rows:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "final":
                    # A cleanup snapshot ends the evidence window but is not a recovered poll.
                    return suspect if event.get("captured_after_cancellation") is True else False
                if kind == "poll_retry":
                    suspect = event.get("server_alive") is True
                elif kind in ("poll_recovered", "task_event") or (
                    kind == "poll_gave_up" and (event.get("reason") == "server_exited" or event.get("attempts") == 0)
                ):
                    suspect = False
    except (OSError, ValueError):
        pass
    return suspect
