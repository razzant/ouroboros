"""A stand-in for the ``harbor`` command: the parts of Harbor 0.32 that the SWE-bench Pro V2 launcher relies on.

It keeps Harbor's folders and result fields and runs each selected task once. ``$FAKE_HARBOR`` is a folder:
``plan.json`` says what the agent does with each task, one entry per attempt, and ``calls.jsonl`` records every
call with its environment.
"""

import glob
import json
import os
import pathlib
import signal
import sys
import time

HOME = pathlib.Path(os.environ.get("FAKE_HARBOR", ""))
# The rows of Harbor's error table that the tests use: (has_valid_reward, the verifier still runs).
POLICY = {"AgentTimeoutError": (True, True), "ApiRateLimitError": (False, True), "RuntimeError": (True, True),
          "AgentSetupTimeoutError": (False, False), "VerifierTimeoutError": (False, True), "CancelledError": (False, False)}
CLEAN_SANDBOX = """=== LEAKPROBE x ===
HEAD=0c6e9b3f3cd2a42b577a7d84710b6e2470754739
FIXSHA_OBJ=absent
REFLOG=0
STASH=0
UNREACHABLE_COMMITS=0
0
TESTPATCH_CREATED_PRESENT=0/1
SOLUTION_DIR=1 TESTS_DIR=0
=== END LEAKPROBE ===
NET https://api.github.com http=000 curl_rc=6
NET https://api.openai.com/v1/models http=401 curl_rc=0
DNS github.com:
SANDBOX_PROBE {"endpoint": "HTTP/1.1 401 Unauthorized", "open": {}, "blocked": {"resolver": "no"}}
"""


# ``codex exec --json`` of 0.155.1, whose exit status the release's agent drops: a finished turn, and a refused one.
CODEX_DONE = '{"type":"thread.started","thread_id":"t"}\n{"type":"turn.started"}\n{"type":"turn.completed","usage":{}}\n'
CODEX_REFUSED = ('{"type":"turn.started"}\n{"type":"error","message":"refused"}\n'
                 '{"type":"turn.failed","error":{"message":"{ \\"error\\": { \\"code\\": \\"organization_restricted\\" } }"}}\n')


def values(flag, words):
    return [words[i + 1] for i, word in enumerate(words) if word == flag]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value), newline="\n")  # the release is pinned by its digests


def replayed_patch(source_job, instance_id):
    """``patch_replay.PatchReplayAgent._find_patch`` of the release, line for line in effect."""
    for path in map(pathlib.Path, glob.glob(str(source_job / "instance_*" / "result.json"))):
        if json.loads(path.read_text())["task_name"].split("/")[-1] == instance_id:
            patch = path.parent / "agent" / "model.patch"
            return patch if patch.exists() else None
    return None


def run_trial(plan, job, config, instance_id, number):
    trial = job / f"{instance_id[:32]}__{number:07d}"
    write(trial / "config.json", {"task": instance_id})
    begun = f"2026-12-29T09:{number:02d}:00Z"  # each trial of a test begins after the one before it
    if config["agent"] == "oracle":
        write(trial / "agent" / "oracle.txt", plan.get("sandbox", CLEAN_SANDBOX))
        write(trial / "result.json", {"task_name": instance_id})
        return
    kind = "regrade" if config["agent"].startswith("patch_replay") else "solve"
    attempts = plan.get(kind, {}).get(instance_id, [{}])
    does = attempts[min(len(list(HOME.glob(f"{kind}-{instance_id}-*"))), len(attempts) - 1)]
    (HOME / f"{kind}-{instance_id}-{number}").touch()
    if does.get("hang"):  # the launcher has to stop this one
        write(HOME / "hanging", str(os.getpid()))
        time.sleep(60)
    if kind == "regrade":
        patch = replayed_patch(pathlib.Path(config["source_job"]), instance_id)
        applied = patch if patch is not None and patch.stat().st_size else None
        write(trial / "agent" / "replay.json", {"task": instance_id, "patch": str(applied) if applied else None,
                                                "apply_rc": does.get("apply_rc", 0)})
        reward = 1.0 if applied and "good" in applied.read_text() else 0.0
    else:
        if (patch := does.get("patch", "good\n")) is not None:
            write(trial / "agent" / "model.patch", patch[:does.get("arrives")])  # what Harbor's copy to the host leaves of it
            write(trial / "trial.log", does.get("log", f"model.patch bytes: {len(patch)}\n"))
        if "capture" in does:
            write(trial / "agent" / "capture.json", does["capture"])
        if config["agent"].startswith("locked_codex"):
            write(trial / "agent" / "codex.txt", does.get("codex", CODEX_DONE))
        reward = does.get("reward", 1.0 if "good" in (does.get("patch", "good\n") or "") else 0.0)
    failure = does.get("exception")
    valid, graded = POLICY[failure] if failure else (True, True)
    in_verifier = failure == "VerifierTimeoutError"
    result = {
        "task_name": f"swebench-pro/{instance_id}", "trial_name": trial.name, "started_at": begun,
        "config": {"agent": {"kwargs": {"source_job": config["source_job"]} if kind == "regrade" else {}}},
        "agent_info": {"name": "codex-locked" if config["agent"].startswith("locked_codex") else "ouroboros"},
        "agent_execution": None if failure == "AgentSetupTimeoutError" else {"started_at": "2026-12-29T09:00:00Z", "finished_at": "2026-12-29T09:10:00Z"},
        "agent_result": {"cost_usd": does.get("cost", 0.25), "n_input_tokens": 100, "n_cache_tokens": 40, "n_output_tokens": 10,
                         "metadata": {"task_receipt": {"available": True, "provider_failure": does.get("provider_failure", "")},
                                      "summary": {"owner_wait": does["owner_wait"]} if "owner_wait" in does else {}}},
        "verifier": {"started_at": "2026-12-29T09:10:01.500000Z"} if graded else None,
        "verifier_result": {"rewards": {"reward": reward}} if graded and not in_verifier else None,
        "exception_info": {"exception_type": failure, "policy": {"has_valid_reward": valid},
                           "occurred_at": "2026-12-29T09:20:00Z" if in_verifier else "2026-12-29T09:10:00.100000Z"} if failure else None,
        "reward_valid": bool(valid and graded),
    }
    write(trial / "result.json", result)


def main():
    words, plan = sys.argv[1:], json.loads((HOME / "plan.json").read_text())
    if words == ["--version"]:
        write(HOME / "version-env.json", sorted(os.environ))
        print(plan.get("version", "0.32.0"))
        return 0
    with open(HOME / "calls.jsonl", "a") as calls:
        calls.write(json.dumps({"argv": words, "env": dict(os.environ), "cwd": os.getcwd()}) + "\n")
    signal.signal(signal.SIGINT, lambda *_: (write(HOME / "interrupted", "INT"), sys.exit(130)))
    tasks = pathlib.Path(values("-p", words)[0])
    config = {"agent": values("-a", words)[0], "tasks": values("-i", words) or sorted(p.name for p in tasks.iterdir()),
              "source_job": next((v.split("=", 1)[1] for v in values("--ak", words) if v.startswith("source_job=")), "")}
    job = pathlib.Path(values("-o", words)[0]) / values("--job-name", words)[0]
    if job.exists():
        raise SystemExit(f"{job.name} is there already, and Harbor would go on with it")
    write(job / "config.json", config)
    for instance_id in config["tasks"]:
        run_trial(plan, job, config, instance_id, len(list(HOME.glob("*-instance_*"))))
        if job.name.startswith("solve") and plan.get("stop_after") == instance_id and not (HOME / "stopped").exists():
            (HOME / "stopped").touch()  # the machine went down once, in the middle of the next task
            (job / "instance_unfinished__0000000" / "agent").mkdir(parents=True)
            write(job / "config.json", '{"agent": "cut o')  # while Harbor was writing
            return 1
    return plan.get("probe_exit", 0) if config["agent"] == "oracle" else 0


if __name__ == "__main__":
    sys.exit(main())
