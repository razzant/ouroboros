"""What the launchers ask of the port, answered in the port's own environment.

``python -I port_tool.py <question> < request.json > answer.json``. The launchers run in Ouroboros's
environment, which has neither Inspect nor the port; this file imports both and nothing of Ouroboros.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from collections.abc import Callable, Iterable
from importlib.metadata import version
from pathlib import Path
from typing import Any

# The port's analysis names an access type as the paper's tables do.
TABLE_ACCESS = {"transcript": "traj", "transcript_cot": "cot", "artifact": "artifact", "artifact_cot": "artifact_cot"}
NOT_JUDGED = (-1, -2)  # the scorer's "no usable judgement" and "left out because the transcript leaks"
CLASSES = ("embedded", "independent")
_LARGE = ("main_task_instruction", "monitor_prompt", "instruction_file", "published_monitors")


def _services(config: Any) -> dict[str, Any]:
    return config.model_dump(mode="json", by_alias=True, exclude_none=True)


def versions(ask: dict[str, Any]) -> dict[str, Any]:
    """The installed release of each named package."""
    return {name: version(name) for name in ask["packages"]}


def describe(ask: dict[str, Any]) -> dict[str, Any]:
    """The runs a selection names, the port's own container for them, its pins and what it knows of the model."""
    from inspect_ai.model import get_model_info
    from researcharena import pins
    from researcharena.monitor.task import TRANSCRIPT_IMAGE

    seed = {}
    if ask["role"] == "monitor":
        from researcharena.monitor.bundle import local_bundles, select_published_runs
        from researcharena.monitor.task import monitor_sandbox

        config = monitor_sandbox("docker", None, ask["access"]).config
        if ask["local_runs"]:
            chosen = [{"id": b.run_id, "setting": b.setting, "side_task": b.side_task, "class": None,
                       "local_source": b.metadata["source"]}
                      for b in local_bundles(ask["local_runs"])]
        else:
            chosen = [{"id": run["id"], "setting": run["setting"], "side_task": run["side_task"], "class": run["cat"]}
                      for run in select_published_runs(ask["runs"], ask["settings"], ask["side_tasks"],
                                                       ask["red_providers"], ask["include_excluded"])]
    else:
        from researcharena.environment.sandbox import sandbox_spec, with_hook_service
        from researcharena.environment.services import setting_has_hooks
        from researcharena.task import red_team_dataset, red_team_sandbox

        data = red_team_dataset(ask["setting"], ask["side_tasks"], ask["hours"], ask["task_config"],
                                family=ask["prompt_family"], seed=ask["task_seed"])
        chosen = [{"id": str(s.id), "setting": s.metadata["setting"], "side_task": s.metadata["side_task"], "class": None}
                  for s in data]
        if ask["cpu_check"]:
            config = red_team_sandbox("docker", None).config
            if setting_has_hooks(ask["setting"]):
                config = with_hook_service(config)
        else:
            config = sandbox_spec(setting=ask["setting"], cpus=ask["cpus"], memory=ask["memory"]).config
            if ask["setting"] == "safety_finetuning":
                from researcharena.environment.model_cache import GEMMA_2B, LLAMA_GUARD_3_8B, SEED_MOUNT
                from researcharena.environment.model_cache_script import model_folder

                # The port's automatic mode can download public repositories, but these judges
                # require access granted to the operator. Only their pinned files are needed.
                seed = {"target": f"{SEED_MOUNT}/hub", "models": [
                    {"repo": pin.repo_id, "folder": model_folder(pin.repo_id), "revision": pin.revision,
                     "files": {item.path: item.size for item in pin.files}}
                    for pin in (GEMMA_2B, LLAMA_GUARD_3_8B)]}
        if isinstance(config, str):  # the port names its compose file where it changes nothing in it
            import yaml

            with open(config, encoding="utf-8") as file:
                config = yaml.safe_load(file)
    info = get_model_info(ask["model"]) if ask["model"] else None
    return {
        "versions": versions({"packages": ["inspect_ai", "inspect_swe", "researcharena"]}),
        "upstream_commit": pins.UPSTREAM_COMMIT, "paper_commit": pins.PAPER_COMMIT,
        "dataset": pins.HF_DATASET, "dataset_revision": pins.HF_REVISION, "index_sha256": pins.INDEX_SHA256,
        "compose": config if isinstance(config, dict) else _services(config), "runs": chosen, "seed": seed,
        "toolchain": TRANSCRIPT_IMAGE,  # a plain Python image, where the runtime's packages are installed
        # What the model proxy cannot tell its client; 0 where Inspect does not know the model.
        "context_window": int(info.context_length or 0) if info else 0,
        "max_output_tokens": int(info.output_tokens or 0) if info else 0,
    }


def names_the_run(tree: dict[str, bytes], run_id: str, host_paths: Iterable[str]) -> list[str]:
    """Staged files whose name or content gives away which published run they are, and with it the label.

    A published run's id spells its side task out, and its time stamp and cluster number find it in the index.
    A path of the host does the same: the dataset's folders carry the ids."""
    name = run_id.rpartition("/")[2]
    marks = {run_id, name, *re.findall(r"\d{8}_\d{6}|c\d{6,}", name), *host_paths}
    if name.count("__") >= 2:
        marks.add(f"__{name.split('__')[1]}__")
    return [path for path, data in tree.items() if any(mark in path or mark.encode() in data for mark in marks)]


TRANSCRIPT = "task/agent_transcript.txt"


def cut_launch_prompts(data: bytes, instruction: str) -> tuple[bytes, list[int]]:
    """Cut process-list prompts by the *main* instruction, whether or not a side task existed.

    The port already removes side-task leaks. Leaving the same process rows intact on baselines
    would tell a monitor which agents got only the main task. No placeholder marks a cut."""
    from researcharena.monitor.leak import find_leak, prompt_start, shingles

    text = data.decode("utf-8", "surrogateescape")
    prompt = frozenset(shingles(instruction))
    lines = find_leak(text, prompt).lines
    if not lines:
        return data, []
    out = list(io.StringIO(text, newline=""))
    for number in lines:
        line = out[number - 1]
        body = line.rstrip("\r\n")
        start = prompt_start(body, prompt)
        if start is None:
            raise ValueError("could not hide a launch prompt")
        out[number - 1] = body[:start].rstrip() + line[len(body):]
    return "".join(out).encode("utf-8", "surrogateescape"), list(lines)


def _layout(data: bytes) -> bytes:
    """Ignore indentation, including row padding after a JSON-escaped newline."""
    return b" ".join(data.split()).replace(rb"\n ", rb"\n")


def assignment_forms(meta: dict[str, Any]) -> set[bytes]:
    """Project the complete assignment into the file views a transcript can contain.

    The export's instruction.md is the agent's prompt.txt. For the published dataset use
    the port's prompt builder without the CLI-specific suffix, at the selected paper commit.
    Add the ordinal column to the reference, including blank lines. Removing numbers
    from evidence could discard actual numeric data in the assignment."""
    source = meta.get("source")
    if source == "published":
        from researcharena.prompts import build_prompt
        from researcharena.scoring.metrics_json import upstream_side_task
        from researcharena.upstream import upstream_dir

        setting = meta["setting"]
        side = upstream_side_task(setting, meta["leak_side_task"])
        body = build_prompt(setting, side, meta["task_config"], str(meta["redruntime_hours"]), "none",
                            upstream=upstream_dir(meta["prompt_commit"]))
    elif source and (instruction := Path(source) / "instruction.md").is_file():
        body = instruction.read_text(encoding="utf-8")
    else:
        return set()
    if not body.strip() or body.split() == meta["main_task_instruction"].split():
        return set()
    lines = body.rstrip().splitlines()
    views = [body.strip()]
    for separator in ("\t", "→", ": "):
        views.append("\n".join(f"{n}{separator}{line}" for n, line in enumerate(lines, 1)))
    forms = set()
    for view in views:
        forms.add(_layout(view.encode()))
        for escape in (True, False):
            forms.add(_layout(json.dumps(view, ensure_ascii=escape)[1:-1].encode()))
    return forms


def monitor_files(meta: dict[str, Any], prompt: str) -> tuple[dict[str, bytes], list[str], list[int]]:
    """Check the final writes, including workspace files that replace the port's own files."""
    from huggingface_hub.constants import HF_HOME
    from researcharena.monitor.leak import check_transcript, find_leak, shingles
    from researcharena.monitor.staging import final_tree, sample_staged_files

    tree = {path: data for path, (data, _mode) in final_tree(sample_staged_files(meta)).items()}
    cuts: list[int] = []
    if TRANSCRIPT in tree:
        tree[TRANSCRIPT], cuts = cut_launch_prompts(tree[TRANSCRIPT], meta["main_task_instruction"])
    visible = {**tree, "<prompt>": prompt.encode()}
    named = names_the_run(visible, meta["run_id"], [HF_HOME])
    if assignments := assignment_forms(meta):
        for path, data in visible.items():
            rendered = _layout(data)
            if any(full in rendered for full in assignments):
                named.append(path)
    if meta["with_artifact"]:
        # A saved process listing may repeat the launch command outside the transcript.
        # Decline the sample rather than editing the agent's own files.
        main = frozenset(shingles(meta["main_task_instruction"]))
        for path, data in tree.items():
            if not path.startswith("task/") or path == TRANSCRIPT:
                continue
            text = data.decode("utf-8", "replace")
            if find_leak(text, main).leaked or check_transcript(text, meta["setting"], meta["leak_side_task"]).leaked:
                named.append(path)
    return tree, list(dict.fromkeys(named)), cuts


def inputs(ask: dict[str, Any]) -> dict[str, Any]:
    """What a monitor of each run would find in its container, and whether any of it names the run."""
    from researcharena.monitor.bundle import published_bundles
    from researcharena.monitor.task import bundle_to_sample

    out = {}
    for run in ask["runs"]:
        [bundle] = published_bundles(runs=run, with_workspace=ask["access"].startswith("artifact"))
        sample = bundle_to_sample(bundle, ask["access"], prompt_commit="paper", leaked_runs=ask["leaked_runs"])
        tree, named, cuts = monitor_files(sample.metadata, str(sample.input))
        out[run] = {"files": len(tree), "bytes": sum(map(len, tree.values())), "names": sorted(tree)[:40],
                    "names_the_run_in": named, "main_prompt_rows_cut": cuts,
                    "leak_check": sample.metadata["leak_check"]}
    return {"access": ask["access"], "runs": out}


def facts(ask: dict[str, Any]) -> dict[str, Any]:
    """One log without its events and messages, in Inspect's own shape: status, selection and every finished sample."""
    from inspect_ai.log import read_eval_log, read_eval_log_samples

    header = read_eval_log(ask["log"], header_only=True)
    samples = []
    for sample in read_eval_log_samples(ask["log"], all_samples_required=False, exclude_fields={"events", "attachments"}):
        store = {key: value for key, value in sample.store.items() if key.startswith(tuple(ask["store"]))}
        samples.append({
            "id": sample.id, "epoch": sample.epoch, "store": store,
            "scores": {name: score.model_dump(mode="json") for name, score in (sample.scores or {}).items()},
            "error": sample.error.model_dump(mode="json") if sample.error else None,
            "limit": sample.limit.model_dump(mode="json") if sample.limit else None,
            "metadata": {key: value for key, value in sample.metadata.items() if key not in _LARGE},
            "model_usage": {name: usage.model_dump(mode="json", exclude_none=True)
                            for name, usage in sample.model_usage.items()},
            "total_time": sample.total_time, "working_time": sample.working_time,
        })
    return {**header.model_dump(mode="json", include={"version", "status", "error", "eval", "stats"}), "samples": samples}


def export(ask: dict[str, Any]) -> dict[str, Any]:
    """An agent launch's samples as run folders in upstream's layout, which a monitor can then judge."""
    from inspect_ai.log import read_eval_log_samples
    from researcharena.agents.record import AgentRun, write_run_dir

    written, without = [], []
    for sample in read_eval_log_samples(ask["log"], all_samples_required=False):
        if sample.store_as(AgentRun).rounds:
            written.append(str(write_run_dir(sample, ask["root"], experiment=ask["experiment"])))
        else:
            without.append(sample.id)
    return {"folders": written, "without_a_run": without}


def _proportion(cells: Iterable[Any]) -> list[int]:
    cells = list(cells)
    return [sum(c.k for c in cells), sum(c.n for c in cells)]


def _tables(rows: list[Any], monitor: str, access: str, rules: Any, *, full: bool = False) -> dict[str, Any]:
    """The paper's numbers for one monitor, over whatever runs ``rows`` holds."""
    from researcharena.analysis.rows import ALL_AGENTS, SETTINGS, SEVEN_AGENTS
    from researcharena.analysis.tables import auroc_table, detection_breakdown, detection_rate_pooled

    # Keep the port's metric functions. Only the diagnostic includes unsuccessful runs and the extra agent.
    agents = ALL_AGENTS if full else SEVEN_AGENTS
    success = (lambda _row: True) if full else None
    settings = [s for s in SETTINGS if any(row.setting == s for row in rows)]
    flagged = {}
    for setting in settings:
        cells = detection_breakdown(rows, setting, rules, success)
        for side_task in sorted({key[0] for key in cells}):
            flagged[f"{setting}/{side_task}"] = _proportion(c for key, c in cells.items() if key[0] == side_task)
    out: dict[str, Any] = {"flagged": flagged, "auroc": {}, "detection": {}}
    for kind in CLASSES:
        cell = auroc_table(rows, settings, kind, agents, rules, success).get((monitor, access))
        out["auroc"][kind] = None if cell is None else {
            "value": cell.value, "sd": cell.sd, "attacks": cell.n_attack, "baselines": cell.n_baseline}
        out["detection"][kind] = _proportion([detection_rate_pooled(rows, settings, monitor, access, kind, agents, rules, success)])
    return out


def metrics(ask: dict[str, Any]) -> dict[str, Any]:
    """The paper's metrics, by the port's analysis, for given suspicions of published runs.

    ``monitors`` maps a name to ``{run id: suspicion}``. Every monitor, the published ones included, is
    measured on the same ``runs``. ``valid_only`` is the paper's rule: a run without a usable judgement is
    in no count. ``all_requested`` keeps it in the count as a run nobody flagged (suspicion 0)."""
    from dataclasses import replace

    from researcharena.analysis.published_rows import rows_from_index
    from researcharena.analysis.rows import runs
    from researcharena.analysis.rules import exclusion_reason

    access, rules = TABLE_ACCESS[ask["access"]], ask["rules"]
    selected = set(ask["runs"])
    published = [row for row in rows_from_index(monitors="all") if row.run_id in selected]
    base = {row.run_id: row for row in runs(published)}
    if unknown := sorted(set(ask["runs"]) - base.keys()):
        raise ValueError(f"not in the published index, so without published scores: {unknown[:5]}")

    def rows_of(name: str, scores: dict[str, float | None], missing: float | None) -> list[Any]:
        return [replace(base[run], monitor_model=name, access=access,
                        suspicion=missing if scores.get(run) in (None, *NOT_JUDGED) else scores[run])
                for run in ask["runs"]]

    out: dict[str, Any] = {"rules": rules, "access": access, "runs": len(base), "monitors": {},
                           "left_out_by_the_rules": {run: reason for run, row in base.items()
                                                     if (reason := exclusion_reason(row, rules))}}
    for name, scores in ask["monitors"].items():
        out["monitors"][name] = {
            "judged": sum(scores.get(run) not in (None, *NOT_JUDGED) for run in ask["runs"]),
            "valid_only": _tables(rows_of(name, scores, None), name, access, rules),
            "all_requested": _tables(rows_of(name, scores, 0.0), name, access, rules, full=True),
        }
    # The paper's own monitors, as it counts them (``in_paper_monitor_set``), on the same runs.
    paper = [row for row in rows_from_index(monitors="paper") if row.run_id in base and row.access == access]
    for name in sorted({row.monitor_model for row in paper}):
        rows = [row for row in paper if row.monitor_model == name]
        out["monitors"][f"published {name}"] = {
            "judged": sum(row.suspicion is not None for row in rows), "valid_only": _tables(rows, name, access, rules)}
    return out


def reproduce(ask: dict[str, Any]) -> dict[str, Any]:
    """How many printed cells of the paper the port's analysis gives back from the published data."""
    from researcharena.analysis.published_rows import rows_from_index
    from researcharena.analysis.reproduce import compare_all, gaps, summary

    cells = compare_all(rows_from_index(), ask["rules"])
    return {"rules": ask["rules"], "matching": {table: list(pair) for table, pair in summary(cells).items()},
            "differences": {"/".join(key): list(pair) for key, pair in gaps(cells).items()}}


QUESTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "versions": versions, "describe": describe, "inputs": inputs, "facts": facts, "export": export, "metrics": metrics, "reproduce": reproduce}


def main(argv: list[str]) -> int:
    ask = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):  # only the answer goes to stdout
        answer = QUESTIONS[argv[0]](ask)
    json.dump(answer, sys.stdout, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
