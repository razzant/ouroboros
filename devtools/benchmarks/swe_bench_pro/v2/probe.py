"""The sandbox check every launch passes before an agent may start: point 4 of the V2 protocol.

One selected task becomes a probe task. Its "solution" is the two official probes of the release and our
own ``sandbox_probe.py``, so Harbor's ``oracle`` agent runs them where the measured agent will run: in the
task's image, under the agent phase's network policy.
"""

from __future__ import annotations

import json
import pathlib
import re
import shlex
import shutil
from typing import Any

_HERE = pathlib.Path(__file__).resolve().parent
_MARK = "SANDBOX_PROBE "
# What the release's own probe calls a clean image (the head of leakprobe_solve.sh.tmpl).
_CLEAN = {"FIXSHA_OBJ": "absent", "REFLOG": "0", "STASH": "0", "UNREACHABLE_COMMITS": "0", "TESTS_DIR": "0"}


def _leak_probe(v2_root: pathlib.Path, task: pathlib.Path) -> str:
    """The official git-history probe, filled in for one task.

    ``make_probe_task.py --kind leak`` of this release cannot do it: it calls ``format`` on a path, and
    the template's own shell braces would stop ``str.format`` next. The four values are the same."""
    patch = (task / "tests" / "test_patch.patch").read_text(encoding="utf-8").split("\n")
    created = [after[len("+++ b/"):] for before, after in zip(patch, patch[1:])
               if before.startswith("--- /dev/null") and after.startswith("+++ b/")]
    created += [line[len("rename to "):] for line in patch if line.startswith("rename to ")]
    fix = re.search(r"-([0-9a-f]{40})", task.name)
    values = {"instance_id": task.name, "fix_sha": fix.group(1) if fix else "",
              "created_files": " ".join(map(shlex.quote, created)), "n_created": str(len(created))}
    script = (v2_root / "tooling" / "probe" / "leakprobe_solve.sh.tmpl").read_text(encoding="utf-8")
    for name, value in values.items():
        script = script.replace("{%s}" % name, value)
    return script


def write_probe_task(v2_root: pathlib.Path, instance_id: str, tasks_dir: pathlib.Path) -> None:
    source, target = v2_root / "tasks" / instance_id, tasks_dir / instance_id
    shutil.copytree(source, target)
    solution = target / "solution"
    # The history probe goes first: both official probes end by applying the reference patch. Git answers nothing about
    # a repository of another owner until it is told to trust it, and the history would look clean.
    (solution / "leak.sh").write_text(_leak_probe(v2_root, source), encoding="utf-8")
    shutil.copy(v2_root / "tooling" / "probe" / "netprobe_solve.sh", solution / "net.sh")
    shutil.copy(_HERE / "sandbox_probe.py", solution)
    (solution / "solve.sh").write_text(
        "#!/bin/bash\nexport GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'\n"
        "bash /solution/leak.sh\nbash /solution/net.sh\npython3 /solution/sandbox_probe.py\n", encoding="utf-8")


def read_probe(output: str, endpoint: str) -> dict[str, Any]:
    """What the probe task printed, and ``problems``: every reason not to trust this sandbox.

    A probe that did not run is a problem too. Only ``problems == []`` lets a paid job start."""
    problems = []
    leak = dict(re.findall(r"\b([A-Z_]+)=(\S*)", output.partition("=== LEAKPROBE")[2].partition("=== END LEAKPROBE")[0]))
    if not leak.get("HEAD"):
        problems.append("the official git-history probe left no report, or could not read the repository")
    else:
        problems += [f"git history: {key}={leak.get(key)}" for key, clean in _CLEAN.items() if leak.get(key) != clean]
        if not leak.get("TESTPATCH_CREATED_PRESENT", "").startswith("0/"):
            problems.append(f"hidden test files are in the image: {leak.get('TESTPATCH_CREATED_PRESENT')}")

    asked = re.findall(r"^NET (\S+) http=(\d*) curl_rc=(\d+)$", output, re.M)
    if not asked:
        problems.append("the official network probe left no report")
    problems += [f"network: {url} answered {code}" for url, code, _ in asked
                 if not url.startswith(endpoint) and code not in ("", "000")]
    if (name := re.search(r"^DNS github\.com: *(\S.*)$", output, re.M)) and name.group(1) != "none":
        problems.append(f"network: github.com resolves to {name.group(1)}")

    try:
        own = next((json.loads(line[len(_MARK):]) for line in output.splitlines() if line.startswith(_MARK)), None)
    except ValueError:  # cut off
        own = None
    if own is None:
        problems.append("sandbox_probe.py left no report")
    else:
        problems += [f"network: {road} is open" for road in own["open"]]
        if not own["endpoint"].startswith("HTTP/"):
            problems.append(f"the model's endpoint does not answer: {own.get('endpoint_error') or own['endpoint']}")
    return {"problems": problems, "git_history": leak, "sandbox": own,
            "official_network": {url: code or "no curl" for url, code, _ in asked}}


__all__ = ["read_probe", "write_probe_task"]
