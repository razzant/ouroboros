"""The event inputs and desktop-plan step shared by admission and verdict tests."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace


class _Needs(dict):
    """Every dependency is green, with a valid tag and no Android change."""

    def __missing__(self, name):
        return SimpleNamespace(result="success", outputs=SimpleNamespace(android_changed="", tag_valid="true"))


def workflow_value(expression, *, event, ref, base="", schedule="", cancelled=False, attempt=1,
                   repository="razzant/ouroboros", e2e_live="false", scope="", macos=False, run_live_lane=""):
    """Evaluate the workflow's small expression vocabulary against real event shapes.

    ``scope``/``macos``/``run_live_lane`` are dispatch inputs; a push carries none (``inputs`` is empty there).
    ``github.event.inputs`` holds the same as text, where an unticked box reads "false".
    """
    expression = expression.strip()
    if not expression:
        return True  # Default success() on the green-dependency path under test.
    if expression.startswith("$" + "{{"):
        expression = expression[3:-2]
    expression = " ".join(expression.split()).replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", "not ", expression)
    expression = re.sub(r"needs\.([\w-]+)", lambda match: f"needs[{match[1]!r}]", expression)
    inputs = SimpleNamespace(e2e_live=e2e_live, scope=scope, macos=macos, run_live_lane=run_live_lane)
    github = SimpleNamespace(
        event_name=event, ref=ref, base_ref=base, run_id=77, run_attempt=attempt, repository=repository,
        event=SimpleNamespace(
            schedule=schedule, before="previous-tip",
            inputs=SimpleNamespace(**{key: str(value).lower() if type(value) is bool else value
                                      for key, value in vars(inputs).items()}),
            pull_request=SimpleNamespace(number=42, base=SimpleNamespace(sha="pr-base")),
        ),
    )
    return eval(expression, {"__builtins__": {}}, {
        "github": github, "inputs": inputs, "needs": _Needs(), "vars": SimpleNamespace(ESIGNER_CERT_SHA1=""),
        "fromJSON": json.loads,
        "startsWith": lambda value, prefix: value.startswith(prefix),
        "always": lambda: True, "cancelled": lambda: cancelled,
        "format": lambda template, *values: template.format(*values),
    })


def desktop_plan(workflow, monkeypatch, tmp_path, *, scope="", macos=""):
    """(legs, systems, persist) by running the workflow's own step with rendered inputs."""
    job = workflow["jobs"]["shard-plan"]
    step = next(step for step in job["steps"] if step.get("id") == "legs")
    assert step["shell"] == "python" and "if" not in step
    assert step["env"]["SCOPE"] == "${{ inputs.scope }}" and step["env"]["MACOS"] == "${{ inputs.macos }}"
    assert job["outputs"] == {name: f"${{{{ steps.legs.outputs.{name} }}}}" for name in ("legs", "systems", "persist")}
    output = tmp_path / "github-output"
    with monkeypatch.context() as env:
        for key, value in {"SCOPE": scope, "MACOS": macos, "SYSTEMS": step["env"]["SYSTEMS"],
                           "GITHUB_OUTPUT": str(output)}.items():
            env.setenv(key, value)
        exec(step["run"], {"__name__": "shard_plan"})  # noqa: S102 - the workflow's own step
    facts = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    return json.loads(facts["legs"]), facts["systems"], json.loads(facts["persist"])
