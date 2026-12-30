"""Ouroboros on a SWE-bench Pro V2 task: the shared Harbor agent plus the protocol's patch capture.

The shared agent installs the product, runs the task and stops the server with everything it started.
Then this class takes the patch. ``capture.json`` says whether the stop was certain.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
from typing import Any, Mapping

from devtools.benchmarks.harbor_agent.agent import OuroborosHarborAgent

_PATCH = "/logs/agent/model.patch"
# The capture of the release's own agents (``tooling/locked_codex.py``), with their time and as lenient as theirs:
# whatever Git makes of the repository the agent left is its answer, nothing included. Four additions. On a full disk
# Git would make nothing of any work, so there has to be room. A Git process that was stopped with the agent leaves its
# index lock behind. The product keeps scripts in ``.ouroboros/`` of the folder they run in while they run. And a diff
# that breaks off halfway gets no name: it would be graded as the answer.
_CAPTURE = ("cd {workspace} && head -c 1000000 /dev/zero > {patch}.part && rm {patch}.part || exit 1; "
            "rm -f .git/index.lock; git add -A; "
            "git diff --cached -- . ':(exclude,glob)**/.ouroboros/**' > {patch}.part || [ ! -s {patch}.part ] "
            "&& mv -f {patch}.part {patch}; git reset -q -- .; "
            "echo \"bytes $(wc -c < {patch})\"; echo \"head $(git rev-parse HEAD)\"")
_CAPTURE_SEC = 300
#: Set by the launcher: ``source_id`` of the checkout that the run's configuration names.
EXPECTED_SOURCE = "OUROBOROS_BENCH_EXPECTED_SOURCE"


def source_id(provenance: Mapping[str, Any]) -> str:
    """What a trial runs with, from ``source_copy_provenance``: the commit and the edits of the checkout, and the digest of
    the product as it is copied into a container. Git's words alone miss a new file that it does not track."""
    return " ".join((provenance.get("head") or "no-commit", provenance.get("tracked_diff_sha256") or "no-edits",
                     (provenance.get("copied_tree") or {}).get("sha256") or "no-product"))


class SweBenchProAgent(OuroborosHarborAgent):
    # The rest is the shared agent's: the task's text word for word, labels that name no benchmark, web tools withheld,
    # no helpers, and a server that is gone before the verifier runs.
    DEFAULT_KWARGS = {
        "workspace_dir": ["/app", "/testbed"],
        "workspace_git": "require",
        "deadline_safety_sec": 60,  # the release's agents stop at 2940 of 3000 seconds
        "max_workers": 2,  # each is a Python process inside the task's 4 GB, beside the project's own tests
    }
    AFTER_TASK_TIMEOUT_SEC = _CAPTURE_SEC + 10
    # The shared agent ends the whole cleanup of an interrupted trial at this limit, so it grows with the capture's.
    _SETTLE_AFTER_CANCEL_SEC = (OuroborosHarborAgent._SETTLE_AFTER_CANCEL_SEC
                                + AFTER_TASK_TIMEOUT_SEC - OuroborosHarborAgent.AFTER_TASK_TIMEOUT_SEC)
    _head_before = ""  # the shared agent calls ``after_task`` even when ``before_task`` could not find it out

    def _git_env(self) -> dict[str, str]:
        # A task may work in a checkout owned by another user. Trust only the workspace the shared agent selected.
        return {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": self.workspace_dir}

    async def before_task(self, environment: Any) -> None:
        answer = await environment.exec(command=f"git -C {shlex.quote(self.workspace_dir)} rev-parse HEAD",
                                        env=self._git_env(), timeout_sec=30)
        self._head_before = ((answer.stdout or "").split() or [""])[-1]  # Docker may put a warning before it
        if answer.return_code or not self._head_before:
            raise RuntimeError("The task image has no readable base commit")
        # Each trial installs the checkout as it stands at that moment. An answer of another source is not the run's.
        if expected := os.environ.get(EXPECTED_SOURCE):
            installed = source_id(json.loads((self.logs_dir / "source-provenance.json").read_text(encoding="utf-8")))
            if installed != expected:
                raise RuntimeError(f"the checkout has changed since the launch: it is at {installed}, the run measures {expected}")

    async def after_task(self, environment: Any, *, interrupted: bool, server_stopped: bool) -> None:
        taken = await environment.exec(command=_CAPTURE.format(workspace=shlex.quote(self.workspace_dir), patch=_PATCH),
                                       env=self._git_env(), timeout_sec=_CAPTURE_SEC)
        said = dict(re.findall(r"^(bytes|head) +(\S+)$", taken.stdout or "", re.M))  # some ``wc`` align the number
        head = said.get("head", "")
        if length := said.get("bytes"):  # in the words of the release's agents. Without them there is no patch (``report.py``)
            (getattr(self, "logger", None) or logging.getLogger(__name__)).info("model.patch bytes: %s", length)
        (self.logs_dir / "capture.json").write_text(json.dumps({
            "head_before": self._head_before, "head_after": head,
            "head_moved": bool(head and self._head_before) and head != self._head_before,
            "interrupted": interrupted, "server_stopped": server_stopped,
        }, indent=1), encoding="utf-8")


__all__ = ["EXPECTED_SOURCE", "SweBenchProAgent", "source_id"]
