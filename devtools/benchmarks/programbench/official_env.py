#!/usr/bin/env python3
"""The part of a ProgramBench run that needs the official package: Harbor tasks in, official scores out.

``run_programbench.py`` starts this file with the pinned ProgramBench checkout's own Python (3.11+), never with
the repository's. Two upstream packages are both called ``programbench``: there ``import programbench`` is the
official one, and Harbor's generator is loaded from its file under another name. Nothing here imports Ouroboros.

``generate`` lets Harbor's generator write its tasks and then changes what METHODOLOGY.md names, nothing else:
the official image by digest for every task, the unprivileged ``agent`` user, the official six hours, one API host,
a check that refuses a readable reference binary, and the answer archive the reference runner would take.
An unexpected template stops it, so a new Harbor version cannot quietly lose one of these.

``score`` reads the official CLI's ``eval.json`` files with the functions that build a leaderboard entry.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
from typing import Any

AGENT_USER = "agent"
WORKSPACE = "/workspace"
REFERENCE = "/opt/programbench/executable"
ANSWER = "submission.tar.gz"
_ARTIFACTS = "/logs/artifacts"  # Harbor brings this folder to the host after the agent phase, also after a timeout
_TEMPLATE_AGENT = "[agent]\ntimeout_sec = 14400\n"
_TEMPLATE_HOSTS = 'allowed_hosts = ["api.anthropic.com", "api.openai.com"]'

# The oracle's solution needs the seed in place. Both paid harnesses get a separate, root-owned
# reference outside the tree they build, search, commit and archive.
def _guard(path: str) -> str:
    return (
        f"runuser -u {AGENT_USER} -- bash -c '"
        f"test -f {path} && test -x {path} && ! test -r {path} && ! head -c 1 {path} >/dev/null 2>&1"
        " && grep -q \"^NoNewPrivs:.1$\" /proc/self/status'"
    )


ORACLE_GUARD = _guard(f"{WORKSPACE}/executable")
REFERENCE_GUARD = (
    f"if [ ! -e {REFERENCE} ]; then mkdir -m 755 /opt/programbench && "
    f"mv {WORKSPACE}/executable {REFERENCE} || exit 1; fi && "
    f"{_guard(REFERENCE)} && runuser -u {AGENT_USER} -- bash -c 'cd {WORKSPACE} && "
    "git config user.name ProgramBench && git config user.email agent@programbench.invalid'"
)
# The reference runner's archive: the whole workspace, taken by the same unprivileged user, so the reference
# binary cannot be in it under any name. An unreadable file is skipped, as there; a write error leaves no archive.
TAKE_ANSWER = (
    f"cd {_ARTIFACTS} && rm -f {ANSWER} && {{ tar --ignore-failed-read -czf {ANSWER}.partial -C {WORKSPACE} . "
    f"2>{ANSWER}.stderr; rc=$?; test $rc -le 1; }} && mv {ANSWER}.partial {ANSWER}"
)


class TemplateChanged(RuntimeError):
    """Harbor's generated task is not the one these edits were written for."""


def _replace(text: str, old: str, new: str, times: int, where: str) -> str:
    if (found := text.count(old)) != times:
        raise TemplateChanged(f"{where}: expected {times} of {old!r}, found {found}")
    return text.replace(old, new)


def _toml(value: Any) -> str:
    return json.dumps(value)  # strings, numbers and flat lists are spelled alike in TOML


def reference_prompt(text: str) -> str:
    """Apply the same path change to Harbor's instruction and mini's system and instance templates.

    Only the agent's output stays at ./executable. Leave the shell examples of forbidden submissions alone.
    """
    location = "The executable is located at `./executable` in the workspace root."
    text = _replace(text, location, f"The reference executable is located at `{REFERENCE}`.", 1, "prompt")
    text = text.replace("`./executable`", f"`{REFERENCE}`")
    return _replace(text, f"produces an executable `{REFERENCE}`", "produces an executable `./executable`", 1, "prompt")


def cleanroom_task(text: str, *, image: str, pinned: str, user: str, timeout_sec: float, api_hosts: list[str]) -> str:
    """Harbor's ``task.toml`` with this method's conditions, checked by reading the result back."""
    import tomllib  # only the official checkout needs Python 3.11

    agent = "[agent]\n" + (f"user = {_toml(user)}\n" if user else "") + f"timeout_sec = {_toml(timeout_sec)}\n"
    text = _replace(text, _TEMPLATE_AGENT, agent, 1, "task.toml")
    text = _replace(text, _TEMPLATE_HOSTS, f"allowed_hosts = {_toml(api_hosts)}", 2, "task.toml")
    text = _replace(text, _toml(image), _toml(pinned), 2, "task.toml")
    guard = REFERENCE_GUARD if user else ORACLE_GUARD
    text += (
        "\n# Added by devtools/benchmarks/programbench: see METHODOLOGY.md, \"Clean room\" and \"Answer archive\".\n"
        "# Every image is the official one by digest, also for the five tasks the header sends elsewhere.\n"
        f"[environment.healthcheck]\ncommand = {_toml(guard)}\n"
        "timeout_sec = 60.0\nretries = 1\n"
        f"\n[[verifier.collect]]\ncommand = {_toml(TAKE_ANSWER)}\nuser = {_toml(AGENT_USER)}\ntimeout_sec = 900.0\n"
    )
    task = tomllib.loads(text)
    applied = {
        "agent": task["agent"] == {**({"user": user} if user else {}), "timeout_sec": timeout_sec,
                                   "network_mode": "allowlist", "allowed_hosts": api_hosts},
        "environment": (task["environment"]["docker_image"], task["environment"]["network_mode"],
                        task["environment"]["allowed_hosts"]) == (pinned, "allowlist", api_hosts),
        "guard": task["environment"]["healthcheck"]["command"] == guard,
        "answer": [hook["command"] for hook in task["verifier"]["collect"]] == [TAKE_ANSWER],
    }
    if missing := sorted(name for name, ok in applied.items() if not ok):
        raise TemplateChanged(f"task.toml does not hold: {', '.join(missing)}")
    return text


def load_generator(harbor_root: pathlib.Path) -> Any:
    path = harbor_root / "adapters" / "programbench" / "src" / "programbench" / "adapter.py"
    spec = importlib.util.spec_from_file_location("harbor_programbench_adapter", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise TemplateChanged(f"no Harbor generator at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up here
    spec.loader.exec_module(module)
    return module


def generate(harbor_root: pathlib.Path, programbench_root: pathlib.Path, output: pathlib.Path,
             plan: dict[str, Any]) -> dict[str, str]:
    """Write one Harbor task per id of ``plan["images"]``; returns ``{instance id: folder name}``."""
    generator = load_generator(harbor_root)
    # Harbor sends five tasks to images of a third party. Every task here runs where it is judged.
    if not isinstance(generator.MIRROR_PATCHED_INSTANCE_IDS, frozenset):
        raise TemplateChanged("the list of mirrored images changed its form")
    generator.MIRROR_PATCHED_INSTANCE_IDS = frozenset()
    adapter = generator.ProgramBenchAdapter(
        programbench_root=programbench_root, output_dir=output, hf_revision=plan["tests_revision"],
        resources=generator.TaskResources(
            cpus=plan["cpus"], memory_mb=plan["memory_mb"], storage_mb=plan["storage_mb"]))
    known = {instance.instance_id for instance in adapter.list_instances()}
    if known != set(plan["known"]):
        raise TemplateChanged("the checkout's tasks are not the pinned ones: "
                              + ", ".join(sorted(known ^ set(plan["known"]))[:5]))
    instruction = (generator.TEMPLATE_DIR / "instruction.md").read_bytes()
    written = {}
    folders = adapter.generate(task_ids=list(plan["images"]))
    for (instance_id, pinned), folder in zip(plan["images"].items(), folders, strict=True):
        image = pinned.partition("@")[0]
        config = folder / "task.toml"
        config.write_text(cleanroom_task(
            config.read_text(encoding="utf-8"), image=image, pinned=pinned, user=plan["agent_user"],
            timeout_sec=plan["timeout_sec"], api_hosts=plan["api_hosts"]), encoding="utf-8")
        for part in ("environment", "tests"):
            recipe = folder / part / "Dockerfile"
            recipe.write_text(_replace(recipe.read_text(encoding="utf-8"), f"FROM {image}\n", f"FROM {pinned}\n", 1,
                                       f"{part}/Dockerfile"), encoding="utf-8")
        if (folder / "instruction.md").read_bytes() != instruction:
            raise TemplateChanged("the instruction depends on the task")
        if plan["agent_user"]:
            (folder / "instruction.md").write_text(reference_prompt(instruction.decode("utf-8")), encoding="utf-8")
        written[instance_id] = folder.name
    return written


def score(tree: pathlib.Path, ids: list[str]) -> dict[str, Any]:
    """The three leaderboard numbers over every assigned task, and what each evaluated answer got.

    The official ``aggregate`` divides by the number given to it, so a task without a score counts as zero,
    as the leaderboard counts one a submission never attempted."""
    from importlib.metadata import version

    from programbench.eval.eval import EvaluationResult
    from programbench.submission import aggregate, benchmark_instances, score_from_tests, test_results_map

    instances = benchmark_instances()
    tasks: dict[str, dict[str, Any]] = {}
    unreadable = []
    for instance_id in ids:
        path = tree / instance_id / f"{instance_id}.eval.json"
        if not path.is_file():
            continue
        try:
            result = EvaluationResult.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            unreadable.append(instance_id)
            continue
        tests = test_results_map(path, instances[instance_id])
        tasks[instance_id] = {
            "score": score_from_tests(tests), "passed": sum(tests.values()), "tests": len(tests),
            "error_code": result.error_code, "branch_errors": sorted(result.test_branch_errors),
        }
    scores = {instance_id: row["score"] for instance_id, row in tasks.items()}
    headline = aggregate(scores, len(ids)).as_dict() if scores else {
        "mean_score": 0.0, "resolved_pct": 0.0, "near_resolved_pct": 0.0,
        "n_instances_attempted": 0, "n_instances_total": len(ids)}
    return {"programbench_version": version("programbench"), "benchmark_size": len(instances),
            "headline": headline, "tasks": tasks, "unreadable": unreadable}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("generate")
    write.add_argument("--harbor-root", type=pathlib.Path, required=True)
    write.add_argument("--programbench-root", type=pathlib.Path, required=True)
    write.add_argument("--output", type=pathlib.Path, required=True)
    read = commands.add_parser("score")
    read.add_argument("--programbench-root", type=pathlib.Path, required=True)
    read.add_argument("--tree", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    request = json.load(sys.stdin)
    try:
        # PyPI and the pinned checkout both call themselves 1.2.5. Only the checkout filters added tests.
        import programbench

        if pathlib.Path(programbench.__file__).resolve().parent != args.programbench_root.resolve() / "src/programbench":
            raise TemplateChanged("this Python imports another ProgramBench. Run uv sync --frozen --no-dev in the checkout")
        answer = (generate(args.harbor_root, args.programbench_root, args.output, request)
                  if args.command == "generate" else score(args.tree, request["ids"]))
    except TemplateChanged as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    json.dump(answer, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
