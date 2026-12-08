"""Read-only, target-bound effects of a version change (Apply, Replace, Restore, ``vcs_rollback``); no engine start,
stop or durable state."""

import platform
import re
import sqlite3
import sys

from ouroboros.engine_pin_policy import (engine_pin_lines, engine_pin_transition, main_on_owned_engine,
                                         refused_target_lines, unchecked_lines)


def _pin_at(repo_dir, sha):
    """The pin ``sha`` names, read in this live process through the tracked Git runner (Stop refuses or ends it) and
    the one parser (``load_runtime_pin``); None without a target or a pin file there. A version switch reads it its own
    way (``store_switch.next_engine_pin``)."""
    from ouroboros.claudexor_runtime import _PIN_FILENAME, load_runtime_pin
    from supervisor.git_ops import _run_git_process_bounded, host_git_env

    if not sha:
        return None
    rc, raw, _error = _run_git_process_bounded(["git", "cat-file", "-p", f"{sha}:ouroboros/{_PIN_FILENAME}"],
                                               timeout=None, cwd=repo_dir, env=host_git_env(), text=False)
    return load_runtime_pin(data=raw) if rc == 0 else None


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
            pin = _pin_at(current_repo_dir(), sha)
        except Exception as exc:
            pin, error = None, str(exc)
        moved = engine_pin_transition(pin, serving)
        # A lower pin is said in the rule's one sentence, the words Restore's dialog says too.
        lines = engine_pin_lines(moved, main=main_on_owned_engine()) if moved["direction"] == "backward" else []
        return {**moved, "source_sha": sha, "error": error or observation_error, "lines": lines}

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


def engine_impact(repo_dir, sha: str, *, unresolved: str = "") -> dict:
    """What moving the code to ``sha`` does to this computer's own engine, said before Restore or ``vcs_rollback`` is
    confirmed (never a refusal): the pin rule's transition for the target's pin against one attach-only handshake
    (never a start; bounded like the Restart Claudexor preview's, so a dialog never waits on a wedged engine; none
    without a target pin to compare), and the lines it says (``engine_pin_lines``: none for a fresh home or an
    unchanged or forward pin). This process's pin answers for an engine that did not answer; the Main chat's route says
    whether Main goes silent with it. A floor refusal this engine data already gave (the standing episode,
    ``claudexor_served_engine``) is said as the known consequence for the target's pin (``refused_target_lines``),
    descriptor or not. A read that leaves the effect unknown (a home whose descriptor cannot be examined, a target that
    could not be resolved, ``unresolved`` being why, or whose pin could not be read, this process's pin behind a silent
    engine) is said as such (``unchecked_lines``). Never raises: what could not be read is ``error``."""
    from ouroboros.claudexor_daemon import owned_daemon_provisioned, read_owned_gateway
    from ouroboros.claudexor_runtime import get_runtime_manager
    from ouroboros.claudexor_served_engine import standing_refusal
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC

    pin = serving = current = refused = None
    errors, unknown = ([unresolved], "the selected version could not be resolved") if unresolved else ([], "")
    try:
        provisioned = owned_daemon_provisioned(strict=True)
    except Exception as exc:  # a descriptor that cannot be examined: unknown, never taken for a fresh home
        provisioned, unknown = None, unknown or "this computer's engine could not be read"
        errors.append(str(exc))
    try:
        pin = _pin_at(repo_dir, sha)
    except Exception as exc:
        errors.append(str(exc))
    if pin is None and sha:  # no pin file, no release in it, or one this reader refuses
        unknown = unknown or "the selected version's Claudexor pin could not be read"
    if provisioned and pin is not None:
        try:
            with read_owned_gateway(timeout_sec=SHORT_POLL_TIMEOUT_SEC) as gateway:
                serving = (gateway.engine_version, gateway.engine_build_sha)
        except Exception as exc:  # the engine did not answer: this process's pin says what the pins show
            errors.append(str(exc))
            try:
                current = get_runtime_manager().pin
            except Exception as pin_exc:
                errors.append(str(pin_exc))
            if current is None:
                unknown = "the engine did not answer and this version's own Claudexor pin could not be read"
    if serving is None:  # a serving engine ended any refusal; otherwise one already given is known, not guessed
        refused = standing_refusal()
    transition = {**engine_pin_transition(pin, serving), "source_sha": sha, "error": "; ".join(errors)}
    if provisioned is False and refused is None:
        return {**transition, "lines": []}  # a fresh home: no engine data here to be refused
    main = main_on_owned_engine()
    if refused is not None:
        return {**transition, "lines": refused_target_lines(refused["pin_version"], pin and pin.version, main=main)}
    lines = engine_pin_lines(transition, current_pin=current, main=main)
    return {**transition, "lines": lines or (unchecked_lines(unknown, main=main) if unknown else [])}
