"""The event inputs, job graph and desktop-plan step shared by admission and verdict tests."""
from __future__ import annotations

import itertools
import json
import re
from types import SimpleNamespace


class _Needs(dict):
    """Every dependency is green unless `results` names another end, with a valid tag and no Android change."""

    def __init__(self, results, outputs):
        super().__init__()
        self.results, self.outputs = results or {}, outputs or {}

    def __missing__(self, name):
        outputs = {"android_changed": "", "tag_valid": "true", **self.outputs.get(name, {})}
        return SimpleNamespace(result=self.results.get(name, "success"), outputs=SimpleNamespace(**outputs))


def workflow_value(expression, *, event, ref, base="", schedule="", cancelled=False, attempt=1, run_id=77,
                   repository="razzant/ouroboros", e2e_live="false", scope="", macos=False, run_live_lane="",
                   macos_after_release=False, signer="", results=None, outputs=None, pr_number=42):
    """Evaluate the workflow's small expression vocabulary against real event shapes.

    ``scope``/``macos``/``run_live_lane`` are dispatch inputs; a push carries none (``inputs`` is empty there).
    ``github.event.inputs`` holds the same as text, where an unticked box reads "false".
    ``macos_after_release`` is an input of the called Claudexor gate, whose ``github`` stays the caller's event.
    ``signer`` is the certificate that signs the Windows installer: the official repository publishes only with one.
    ``results`` and ``outputs`` are the `needs` jobs that ended otherwise than green, and what jobs handed on.
    """
    expression = expression.strip()
    if not expression:
        return True  # Default success() on the green-dependency path under test.
    if expression.startswith("$" + "{{"):
        expression = expression[3:-2]
    expression = " ".join(expression.split()).replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", "not ", expression)
    expression = re.sub(r"needs\.([\w-]+)", lambda match: f"needs[{match[1]!r}]", expression)
    dispatch = {"e2e_live": e2e_live, "scope": scope, "macos": macos, "run_live_lane": run_live_lane}
    github = SimpleNamespace(
        event_name=event, ref=ref, base_ref=base, run_id=str(run_id), run_attempt=str(attempt), repository=repository,
        event=SimpleNamespace(
            schedule=schedule, before="previous-tip",
            inputs=SimpleNamespace(**{key: str(value).lower() if type(value) is bool else value
                                      for key, value in dispatch.items()}),
            pull_request=SimpleNamespace(number=pr_number if event == "pull_request" else "",
                                         base=SimpleNamespace(sha="pr-base")),
        ),
    )
    return eval(expression, {"__builtins__": {}}, {
        "github": github, "inputs": SimpleNamespace(**dispatch, macos_after_release=macos_after_release),
        "needs": _Needs(results, outputs), "vars": SimpleNamespace(ESIGNER_CERT_SHA1=signer),
        "fromJSON": json.loads,
        "startsWith": lambda value, prefix: value.startswith(prefix),
        "always": lambda: True, "cancelled": lambda: cancelled,
        "format": lambda template, *values: template.format(*values),
    })


def job_needs(job) -> list[str]:
    """The jobs `needs` names, which YAML may spell as one string."""
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else needs


def job_results(workflow, *, ended=None, **facts) -> dict[str, str]:
    """Every job's result in one run: `skipped` where its own `if` or its `needs` keep it from starting.

    A job that starts ends green, or as ``ended`` says. GitHub adds success() to a condition without a status
    function, and success() asks every job upstream, not only the ones `needs` names.
    """
    jobs, results, upstream = workflow["jobs"], {}, {}

    def settle(name):
        if name in results:
            return
        needs = job_needs(jobs[name])
        for need in needs:
            settle(need)
        upstream[name] = set(needs).union(*(upstream[need] for need in needs))
        condition = str(jobs[name].get("if", ""))
        asks = re.search(r"\b(?:always|cancelled|failure|success)\(\)", condition)
        starts = ((asks or all(results[need] == "success" for need in upstream[name]))
                  and workflow_value(condition, results=results, **facts))
        results[name] = (ended or {}).get(name, "success") if starts else "skipped"

    for name in jobs:
        settle(name)
    return results


def matrix_rows(job, **facts) -> list[dict]:
    """The rows GitHub starts for a job: the product of its axes without those an `exclude` rule matches, then each
    `include` row merged into the product rows whose axes it keeps, or standing by itself when it keeps none. A job
    without a matrix is one row."""
    if "strategy" not in job:
        return [{"os": job["runs-on"]}]
    matrix = {key: workflow_value(value, **facts) if isinstance(value, str) else value
              for key, value in job["strategy"]["matrix"].items()}
    include, exclude = matrix.pop("include", []), matrix.pop("exclude", [])
    product = [dict(zip(matrix, values)) for values in itertools.product(*matrix.values())] if matrix else []
    product = [row for row in product if not any(rule.items() <= row.items() for rule in exclude)]
    rows = [dict(row) for row in product]
    for extra in include:
        kept = [row for row, axes in zip(rows, product) if all(extra.get(key, axes[key]) == axes[key] for key in axes)]
        for row in kept:
            row.update(extra)
        if not kept:
            rows.append(dict(extra))
    return rows


def desktop_plan(workflow, monkeypatch, tmp_path, *, scope="", macos="", late=False):
    """(legs, systems, persist) by running the workflow's own step with rendered inputs.

    Only a pushed tag carries no inputs, so a run that names a scope was started by hand. ``late`` returns the
    lists of the legs that wait for the release.
    """
    job = workflow["jobs"]["shard-plan"]
    step = next(step for step in job["steps"] if step.get("id") == "legs")
    assert step["shell"] == "python" and "if" not in step
    assert step["env"]["SCOPE"] == "${{ inputs.scope }}" and step["env"]["MACOS"] == "${{ inputs.macos }}"
    assert job["outputs"] == {name: f"${{{{ steps.legs.outputs.{name} }}}}" for name in (
        "legs", "systems", "persist", "mac_legs", "mac_systems", "mac_persist")}
    pushed = workflow_value(step["env"]["PUSHED"], event="workflow_dispatch" if scope else "push", ref="refs/tags/v7.0.0")
    output = tmp_path / "github-output"
    with monkeypatch.context() as env:
        for key, value in {"SCOPE": scope, "MACOS": macos, "PUSHED": str(pushed).lower(),
                           "SYSTEMS": step["env"]["SYSTEMS"], "GITHUB_OUTPUT": str(output)}.items():
            env.setenv(key, value)
        exec(step["run"], {"__name__": "shard_plan"})  # noqa: S102 - the workflow's own step
    facts = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    part = "mac_" if late else ""
    return json.loads(facts[part + "legs"]), facts[part + "systems"], json.loads(facts[part + "persist"])
