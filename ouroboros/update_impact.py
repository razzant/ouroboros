"""Read-only, target-bound effects of a version change (Apply, Replace, Restore, ``vcs_rollback``); no engine start,
stop or durable state."""

import platform
import re
import sqlite3
import sys

from ouroboros.engine_pin_policy import engine_pin_lines, engine_pin_transition, main_on_owned_engine, unchecked_lines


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


def records_impact(repo_dir, sha) -> dict:
    """What the target cannot read of this install's saved calls: finished tasks' records in their dense form
    (``call_record_fold``), for a body from before it: said by Restore, Replace and ``vcs_rollback``, which land on that
    version exactly (a merge keeps its reader). ``lines`` is empty when it reads them all or none was folded:
    ``began`` stands on the job's row before the first container changes; the number is only what the walks counted."""
    from ouroboros import config, maintenance_jobs
    from ouroboros.git_observation import read_target_files

    reader = "ouroboros/task_source_dense.py"
    try:
        row = maintenance_jobs.job(config.DATA_DIR, "call_records") or {}
        reads = not row.get("began") or read_target_files(repo_dir, sha, [reader])[reader] is not None
    except Exception:  # an unread store, or a target Git could not show: unknown, never "nothing changes"
        return {"lines": ["Whether that version reads the saved model calls of finished tasks could not be checked."]}
    tasks = ((row.get("totals") or {}).get("calls") or {}).get("compressed") or 0
    return {"lines": [] if reads else [
        f"That version cannot read the saved model and tool calls of {f'{tasks:,} ' if tasks else ''}finished tasks "
        "until you update again: they are compressed. Nothing is lost."]}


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


def _said(pin, serving, record, current, *, main) -> list:
    """The rule's lines for moving to ``pin``, from the one stand-in for what this data served that Apply, Replace and
    Restore share: a normal-mode handshake (``serving``); else the record of the release that served it
    (``claudexor_served_runtime``), said as having served it (recorded …), never as serving now; else this process's
    pin (``current``; ``None`` for a fresh home), whose sentence is conditional."""
    if serving is None and record is not None:
        moved = engine_pin_transition(pin, (record["version"], record["build_sha"]))
        return engine_pin_lines(moved, main=main, served_at=record["recorded_at"])
    return engine_pin_lines(engine_pin_transition(pin, serving), current_pin=current, main=main)


def update_effects(plan: dict) -> dict:
    """One attach-only handshake/status observation for both merge and replacement choices. Each says a lower target
    pin's cost in the rule's one sentence, the words Restore's dialog says (``_said``): an engine that does not answer,
    or answers in recovery only, is stood in for by the record of what served this data, else this process's pin."""
    from ouroboros.claudexor_daemon import owned_daemon_provisioned, read_owned_gateway
    from ouroboros.claudexor_exit_facts import runtime_facts
    from ouroboros.claudexor_runtime import get_runtime_manager
    from ouroboros.claudexor_served_runtime import read_served
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC
    from supervisor.git_ops import current_repo_dir

    serving, normal, active = None, None, None
    observation_error = ""
    provisioned = owned_daemon_provisioned()
    if provisioned:
        try:
            with read_owned_gateway() as gateway:
                serving = (gateway.engine_version, gateway.engine_build_sha)
                normal = None if getattr(gateway, "serving_mode", "") == "recovery_only" else serving
                admission = runtime_facts(gateway.daemon_status(timeout_sec=SHORT_POLL_TIMEOUT_SEC))["admission"]
                active = admission.get("active") if admission else None
        except Exception as exc:
            observation_error = str(exc)
    else:
        observation_error = "The owned engine is not provisioned."
    record = read_served() if normal is None else None
    current = get_runtime_manager().pin if normal is None and record is None and provisioned else None
    main = main_on_owned_engine()
    known = active is not None and all(type(active.get(key)) is int for key in ("model", "non_model"))
    target = str(plan.get("target_sha") or "")
    merge = str(plan.get("merge_commit") or target)

    def transition(sha):
        error = ""
        try:
            pin = _pin_at(current_repo_dir(), sha)
        except Exception as exc:
            pin, error = None, str(exc)
        return {**engine_pin_transition(pin, serving), "source_sha": sha, "error": error or observation_error,
                "lines": _said(pin, normal, record, current, main=main)}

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
    unchanged or forward pin). An engine that did not answer or answered in journal recovery (``recovery_only``: never
    said to be serving) is stood in for as Apply's and Replace's are (``_said``; ``serving`` stays the handshake's). A
    home is fresh only with neither a descriptor nor a record. A read that leaves the effect unknown (a home whose
    descriptor cannot be examined, a silent engine whose record cannot be read, a target that could not be resolved,
    ``unresolved`` being why, or whose pin could not be read, this process's pin behind a silent engine) is said as such
    (``unchecked_lines``); the Main chat's route says whether Main goes silent with it. Never raises: what could not be
    read is ``error``."""
    from ouroboros.claudexor_daemon import owned_daemon_provisioned, read_owned_gateway
    from ouroboros.claudexor_runtime import get_runtime_manager
    from ouroboros.claudexor_served_runtime import read_served
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC
    from ouroboros.git_observation import local_git_objects

    pin = serving = current = record = None
    errors, unknown = ([unresolved], "the selected version could not be resolved") if unresolved else ([], "")
    try:
        provisioned = owned_daemon_provisioned(strict=True)
    except Exception as exc:  # a descriptor that cannot be examined: unknown, never taken for a fresh home
        provisioned, unknown = None, unknown or "this computer's engine could not be read"
        errors.append(str(exc))
    unread = ""
    try:
        record = read_served(strict=True)
    except Exception as exc:  # unreadable, not absent: which release served this data is unknown
        unread = "the record of the engine that served this data could not be read"
        errors.append(str(exc))
    try:
        with local_git_objects():  # Restore and vcs_rollback share this read. Apply has its own preflight.
            pin = _pin_at(repo_dir, sha)
    except Exception as exc:
        errors.append(str(exc))
    if pin is None and sha:  # no pin file, no release in it, or one this reader refuses
        unknown = unknown or "the selected version's Claudexor pin could not be read"
    if provisioned and pin is not None:
        try:
            with read_owned_gateway(timeout_sec=SHORT_POLL_TIMEOUT_SEC) as gateway:
                if getattr(gateway, "serving_mode", "") == "recovery_only":  # it answers, but is not serving yet
                    raise RuntimeError("the owned engine is in recovery_only mode")
                serving = (gateway.engine_version, gateway.engine_build_sha)
        except Exception as exc:  # not answering, or not serving: the record, else this process's pin
            errors.append(str(exc))
            if record is None:
                try:
                    current = get_runtime_manager().pin
                except Exception as pin_exc:
                    errors.append(str(pin_exc))
                if current is None:
                    unknown = "the engine did not answer and this version's own Claudexor pin could not be read"
    if serving is None and unread:
        unknown = unknown or unread
    transition = {**engine_pin_transition(pin, serving), "source_sha": sha, "error": "; ".join(errors)}
    if provisioned is False and record is None and not unread:
        return {**transition, "lines": []}  # a fresh home: no engine data here to be refused
    main = main_on_owned_engine()
    lines = _said(pin, serving, record, current, main=main)
    return {**transition, "lines": lines or (unchecked_lines(unknown, main=main) if unknown else [])}
