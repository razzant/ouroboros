"""Read-only, target-bound effects of a version change (Apply, Replace, Restore, ``vcs_rollback``); no engine start,
stop or durable state."""

import platform
import re
import sqlite3
import sys

from ouroboros.engine_pin_policy import engine_pin_lines, engine_pin_transition, main_on_owned_engine


def _bundle_runtime(sha):
    """The target's published documentation, not an assertion about a downloaded artifact.

    README owns the current bundle statement. No duplicated runtime version table;
    an absent/changed statement remains unknown. This parser only reads metadata.
    """
    from supervisor.git_ops import git_capture

    rc, readme, _error = git_capture(["git", "show", f"{sha}:README.md"])
    match = re.search(r"^Desktop downloads bundle CPython ([0-9.]+) and SQLite ([0-9.]+)\.", readme, re.MULTILINE) if rc == 0 else None
    return {"python": match[1] if match else None, "sqlite": match[2] if match else None,
            "basis": "target_documentation", "source": f"{sha}:README.md"}


def update_effects(plan: dict) -> dict:
    """One attach-only handshake/status observation for both merge and replacement choices."""
    from ouroboros.claudexor_daemon import owned_daemon_provisioned, read_owned_gateway
    from ouroboros.claudexor_exit_facts import runtime_facts
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC
    from ouroboros.store_switch import next_engine_pin
    from supervisor.git_ops import current_repo_dir

    serving, active = None, None
    observation_error = ""
    if owned_daemon_provisioned():
        try:
            with read_owned_gateway() as gateway:
                serving = (gateway.engine_version, gateway.engine_build_sha)
                admission = runtime_facts(gateway.daemon_status(timeout_sec=SHORT_POLL_TIMEOUT_SEC))["admission"]
                active = admission.get("active") if admission else None
        except Exception as exc:
            observation_error = str(exc)
    else:
        observation_error = "The owned engine is not provisioned."
    known = active is not None and all(type(active.get(key)) is int for key in ("model", "non_model"))
    target = str(plan.get("target_sha") or "")
    merge = str(plan.get("merge_commit") or target)

    def transition(sha):
        error = ""
        try:
            pin = next_engine_pin(current_repo_dir(), sha)
        except Exception as exc:
            pin, error = None, str(exc)
        return {**engine_pin_transition(pin, serving), "source_sha": sha,
                "error": error or observation_error}

    return {
        "target_sha": target,
        "engine": transition(merge), "replacement_engine": transition(target),
        "provisional": not bool(plan.get("merge_commit")),
        "active_work": {"status": "known" if known else "unknown",
                        "model": active.get("model") if active else None,
                        "non_model": active.get("non_model") if active else None,
                        "total": sum(active.values()) if known else None},
        "runtime": {"installed": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                                  "executable": sys.executable},
                    "bundle": _bundle_runtime(target), "changed_by_apply": False},
    }


def engine_impact(repo_dir, sha: str) -> dict:
    """What moving the code to ``sha`` does to this computer's own engine, said before Restore or ``vcs_rollback`` is
    confirmed (never a refusal): the pin rule's transition for the target's pin against one attach-only handshake
    (never a start, bounded like the Restart Claudexor preview's, so a dialog never waits on a wedged engine), and the
    lines it says (``engine_pin_lines``: none for an unprovisioned home or an unchanged or forward pin). This process's
    pin answers for an engine that did not answer; Main's route says whether Main goes silent with it. Never raises:
    what could not be read is ``error``."""
    from ouroboros.claudexor_daemon import owned_daemon_provisioned, read_owned_gateway
    from ouroboros.claudexor_runtime import get_runtime_manager
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC
    from ouroboros.store_switch import next_engine_pin

    pin, serving, provisioned, error = None, None, False, ""
    try:
        pin = next_engine_pin(repo_dir, sha)
        provisioned = owned_daemon_provisioned()
        if provisioned:
            with read_owned_gateway(timeout_sec=SHORT_POLL_TIMEOUT_SEC) as gateway:
                serving = (gateway.engine_version, gateway.engine_build_sha)
    except Exception as exc:
        error = str(exc)
    transition = {**engine_pin_transition(pin, serving), "source_sha": sha, "error": error}
    lines = (engine_pin_lines(transition, current_pin=get_runtime_manager().pin if serving is None else None,
                              main=main_on_owned_engine()) if provisioned else [])
    return {**transition, "lines": lines}
