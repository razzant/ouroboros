"""A private source body, candidate and restart receipt for adoption tests."""
import json
import pathlib
import subprocess
import sys

from ouroboros import body_adoption, body_candidate, body_switch
from tests.body_candidate_support import (
    RICH_CHANGE, candidate_commit, git, isolate, make_ctx, make_serving, restart_receipt, rich_commit, run_entry,
)

STOPPED = {"state": "completed", "unconfirmed": []}
EXITED = {"doomed": [4001, 4002], "dead": [4001, 4002], "unconfirmed": [], "cleanup_ok": True, "snapshot_ok": True}


class Scene:
    def __init__(self, tmp_path, monkeypatch, task_id="root-adopt"):
        self.serving = make_serving(tmp_path)
        self.data = isolate(monkeypatch, tmp_path)
        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
        self.report = tmp_path / "report.jsonl"
        self.ctx = make_ctx(self.serving, self.data, task_id)
        body_candidate.prepare(self.ctx)
        self.candidate = pathlib.Path(self.ctx.repo_dir)
        self.old = git(self.serving, "rev-parse", "HEAD")
        self.cand = ""

    def commit(self, **kwargs):
        self.cand = candidate_commit(self.candidate, **kwargs) if kwargs else rich_commit(self.candidate)
        body_candidate.record_reviewed_commit(self.ctx, self.cand)
        return self.cand

    def authorize(self, reason="adopt it"):
        handoff = body_adoption.authorize(self.ctx, self.cand, reason=reason)
        restart_receipt(self.data, self.cand, reason)  # what request_restart writes beside it
        return handoff

    def arm(self, reason="adopt it", **overrides):
        ok, msg = body_adoption.bind_restart(lambda **_kw: (True, "ok"), self.data, reason)(
            reason="agent_restart_request", unsynced_policy="rescue_and_block")
        assert ok, msg
        return body_adoption.arm(self.data, **{"worker_exits": EXITED, "live_children": [], "owned_stop": STOPPED,
                                                "owner_restart": False, **overrides})

    def boot(self, *argv, entry="server.py", **env):
        return run_entry(self.serving, *argv, entry=entry, env={"TOY_REPORT": str(self.report), **env})

    def reports(self):
        return [json.loads(line) for line in self.report.read_text().splitlines()] if self.report.exists() else []

    def phase(self):
        return body_adoption.read(self.data).get("phase", "")

    def attest(self):
        """What the booting process records before its imports (the hook's ``switched`` branch)."""
        body_switch._attest_loaded(str(self.serving), body_adoption.read(self.data))
        return getattr(sys, "_ouroboros_body_generation", {})

    def pointer(self):
        return pathlib.Path(body_switch.pointer_path(str(self.serving)))

    def switch_paths(self):
        return [*RICH_CHANGE, "server.py", "ouroboros/gone.py"]

    def side_of(self, path):
        """'old' / 'new' / 'foreign' for the bytes on disk at one switch path."""
        full = self.serving / path
        sides = {}
        for name, rev in (("old", self.old), ("new", self.cand)):
            shown = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=self.serving, capture_output=True)
            sides[name] = shown.stdout if shown.returncode == 0 else None
        have = full.read_bytes() if full.exists() else None
        return "new" if have == sides["new"] else "old" if have == sides["old"] else "foreign"
