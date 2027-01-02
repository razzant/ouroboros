"""Registry names used by both launchers and the disclosure ledger."""

from argparse import ArgumentTypeError

TB21 = "terminal-bench/terminal-bench-2-1"
TB41 = "terminal-bench/terminal-bench@4.1.0"
TB41_CPU = "terminal-bench/terminal-bench-cpu-only@4.1.0"
TASK_COUNTS = {TB41: 66, TB41_CPU: 63}

FRONTIER_HARNESS_DATASET = "frontier-harness-eval/frontier-harness-v1.1"
FRONTIER_BENCH_DATASET = "frontier-bench/frontier-bench"  # historical jobs
PRESETS = {"tb4.1": TB41, "tb4.1-cpu": TB41_CPU, "tb2.1": TB21, "frontier-harness-v1.1": FRONTIER_HARNESS_DATASET}
HARBOR_VERSION = "0.32.0"


def registry_name(name: str) -> str:
    """argparse ``type=`` for ``--dataset``: the one spelling that the task count, agent policy and ledger of 4.1 hang on.

    The v4.1.0 release notes used an earlier CPU package name. Harbor publishes it under cpu-only. Any other ref of
    these packages is refused, a digest of the same release included: it would silently run under the 2.1 policy."""
    if name == "terminal-bench/terminal-bench-cpu@4.1.0":
        return TB41_CPU
    for pinned in TASK_COUNTS:
        if name != pinned and name.partition("@")[0] == pinned.partition("@")[0]:
            raise ArgumentTypeError(f"these launchers know this package only as {pinned}")
    return name


def agent_options(dataset: str) -> dict[str, object]:
    """Where a 4.1 job differs from the class's 2.1 defaults, stored with the job. Old jobs keep the 2.1 policy.

    The task's text goes in verbatim, and its folder is the image's own, even a subdirectory or no repository. The task's
    labels are the shared agent's: the product shows them to the model, and the class's own name the benchmark. The server
    stops at the end, but what the agent left running stays (``service_teardown``, the class's own): the verifier is
    separate, yet Harbor first runs the task's collect hooks in the agent's container, and until then the customers of
    live-database-cutover use the service that the agent put there. The record of an 8-hour task takes longer to keep,
    so the task ends a minute before Harbor's limit."""
    if dataset not in TASK_COUNTS:
        return {}
    return {"workspace_dir": "", "workspace_git": "leave", "instruction_suffix": "",
            "task_fields": {"source": "harbor", "actor_id": "harbor-agent"},
            "leave_server_running_for_verifier": False, "deadline_safety_sec": 60}


def harbor_model(dataset: str, model: str) -> str:
    """The Hub joins 4.1 trials on the full provider/model identifier. Keep legacy job names intact."""
    if dataset in TASK_COUNTS:
        return model.replace("::", "/", 1)
    return f"ouroboros-{model.replace('/', '-')}"


#: All that a 4.1 job may take from --base-job-config: where it runs and how it reports. The launcher's flags override the
#: attempts, the concurrency and the agents. Any other field, one of a later Harbor included, can change the tasks, their
#: limits or their network, so it must keep its default.
_JOB_KEYS = frozenset({"schema_version", "job_name", "jobs_dir", "n_samples", "n_attempts", "n_concurrent_trials", "debug",
                       "quiet", "skip_credential_checks", "agents", "environment", "verifier", "retry"})
_ENVIRONMENT_KEYS = frozenset({"type", "import_path", "force_build", "delete", "suppress_override_warnings"})
#: Beside null and an empty list or table, what a field may hold without changing the task. ``False`` is the default of
#: these switches alone: for a number it means zero. leaderboard/src/leaderboard/ci/static_analysis.py permits the overall
#: multiplier to be 1, and leaderboard/runs/launch.sh has the backend guarantee the task's own resources.
_SAME_TASK = {"timeout_multiplier": (1,), "cpu_enforcement_policy": ("auto", "guarantee"),
              "memory_enforcement_policy": ("auto", "guarantee"),
              **dict.fromkeys(("install_only", "atif_allow_major_conversion", "stream", "record", "disable"), (False,))}


def check_job_config(config: dict) -> None:
    """Refuse a merged 4.1 JobConfig that sets anything else. This is stricter than the official check, which looks at
    limits and resources alone. A retry is refused because Harbor deletes the failed attempt, and its cost, first."""
    def changes(section: dict, keys: frozenset) -> list[str]:
        return [key for key, value in section.items()
                if key not in keys and value not in (None, [], {}) and value not in _SAME_TASK.get(key, ())]

    environment, verifier, retry = (config.get(key) or {} for key in ("environment", "verifier", "retry"))
    if not all(isinstance(section, dict) for section in (environment, verifier, retry)):
        raise ValueError("environment, verifier and retry must be mappings")
    refused = [*changes(config, _JOB_KEYS), *(f"environment.{key}" for key in changes(environment, _ENVIRONMENT_KEYS)),
               *(f"verifier.{key}" for key in changes(verifier, frozenset())), *["retry.max_retries"] * bool(retry.get("max_retries"))]
    if refused:
        raise ValueError("This launcher runs 4.1 on the released tasks with their own resources, network and limits, and "
                         "tries each attempt once. Remove " + ", ".join(sorted(refused)))
