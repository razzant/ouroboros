"""One addressed, observed server per SWE-bench or Harness Bench Fast run.

The adapters decide when to start and which choices define a series. Ownership,
readback and shutdown must be identical whether a CLI or an external harness
submits the run's tasks. Nothing here can start a default installation.
"""
from __future__ import annotations

import os
import pathlib
import tempfile
from typing import Any, Mapping
from urllib.parse import urlsplit

from devtools.benchmarks.common.model_slots import read_benchmark_settings


def refused_before_acceptance(proc: Any, result_json: pathlib.Path) -> bool:
    """A typed CLI startup refusal, with no accepted-task result. An accepted task may quote the words."""
    return (proc.returncode == 2 and not result_json.exists()
            and "error: HTTP 503: supervisor is still starting" in str(proc.stderr).splitlines())


class ServerNotUsable(RuntimeError):
    """No task has been sent: the selected server failed admission."""


_MAIN = "OUROBOROS_MODEL"
_RECHECK = "OUROBOROS_MODEL_SAFETY_RECHECK"


class RunServer:
    """Never a default address: a shell's ``OUROBOROS_URL`` or port 8765 can belong to another installation.

    ``record`` receives the typed facts. An attached server is only read: it keeps its settings,
    and nothing is started, saved or restarted there."""

    def __init__(self, *, model: str, settings_path: pathlib.Path, named: bool, record: dict[str, Any],
                 url: str = "", data_root: pathlib.Path | None = None) -> None:
        self.model, self.settings_path, self.named, self.record = model, settings_path, named, record
        self.attached, self.base_url, self.data_root = bool(url), url.rstrip("/"), data_root
        self.server: Any = None
        self.asked: tuple[dict[str, Any], set[str]] | None = None
        self.served: dict[str, Any] = {}  # the settings as admitted: compared in memory at the end, never recorded

    def attach(self) -> None:
        """Hold the named server to ``--model`` and to what ``--settings-path`` names; report the rest as served."""
        from devtools.benchmarks.common import run_profile

        source = self.read_source() if self.named else {}
        choices, private = run_profile.profile_choices(source, "named by --settings-path")
        expected = {key: value for key, (value, _) in choices.items() if key in run_profile.OBSERVED_KEYS}
        if self.model:
            if any(not run_profile.model_routes_match(expected[key], self.model)
                   for key in (_MAIN, _RECHECK) if key in expected and (key == _MAIN or expected[key])):
                raise ServerNotUsable("--model conflicts with a named model in --settings-path")
            expected[_MAIN] = self.model
        self.record["settings_source"] = {"source": "attached_server"}
        if expected or self.named:
            self.record["settings_source"].update(
                compared=sorted(expected), not_compared=sorted({*choices, *private} - expected.keys()))
        self._admit((expected, set(expected)))
        if self.model:
            self.model = self.served[_MAIN]

    def read_source(self) -> dict[str, Any]:
        if self.named and not self.settings_path.is_file():
            raise ServerNotUsable("--settings-path names no file")
        try:
            return read_benchmark_settings(self.settings_path)
        except (OSError, ValueError) as exc:
            raise ServerNotUsable(f"the settings file cannot be read ({type(exc).__name__})") from exc

    def start(self, profile: Mapping[str, Any], *, repo_dir: pathlib.Path, parent: pathlib.Path,
              ready_timeout: float = 300.0) -> None:
        from devtools.benchmarks.common import run_profile, server_runner

        self.record["settings_source"] = profile["settings_source"]
        self.model = profile.get("model", self.model)  # as the run's own connection spells it
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = pathlib.Path(tempfile.mkdtemp(prefix="server-", dir=parent))
        self.data_root = self.data_root or root / "data"
        try:
            origin = run_profile.claim_data_root(self.data_root, fresh=True)
            left_behind = run_profile.clone_checkout(repo_dir, root / "seed" / "repo")
            self.settings_path = run_profile.write_private_settings(root / "settings.json", profile["document"])
            self.named = True
            self.record["own_server"] = {
                "data_root": origin, "untracked_files_left_behind": left_behind,
                "skills_already_installed": len(run_profile.installed_skills(self.data_root))}
            self.server = server_runner.IsolatedServer(
                root / "seed" / "repo", self.data_root, self.settings_path,
                settings_authoritative_env=True, stdio_path=root / "server.log")
            self.server.start(ready_timeout=ready_timeout)
        except run_profile.ForeignDataRoot as exc:
            raise ServerNotUsable(f"invalid benchmark data root: {exc}") from exc
        except (OSError, RuntimeError) as exc:
            raise ServerNotUsable(f"the run's own server did not start: {exc}") from exc
        self.base_url = self.server.base_url
        self.record["runtime_attestation"] = {key: self.server.attestation.get(key) for key in (
            "runtime_version", "repo_head", "repo_version", "ok", "reason", "overridden")}
        chosen = {key for key in profile["settings_source"]["deviations"]}
        self._admit((run_profile.expected_values(profile["document"]), chosen))

    def _admit(self, asked: tuple[dict[str, Any], set[str]]) -> None:
        seen = self.record["server_observation"] = self._observe(asked, self.served)
        if seen["refuse"]:
            raise ServerNotUsable("the selected server does not match this run: " + ", ".join(seen["refuse"]))
        self.asked = asked

    def _observe(self, asked: tuple[dict[str, Any], set[str]], raw: dict[str, Any]) -> dict[str, Any]:
        from devtools.benchmarks.common import run_profile

        return run_profile.observe_server(self.base_url, expected=asked[0], chosen=asked[1],
                                          data_root=self.data_root, attached=self.attached, fixed_model=self.model,
                                          raw=raw)

    def cli_env(self, repo_dir: pathlib.Path) -> dict[str, str]:
        """The CLI is only a client of this server: no inherited address, data root or proxy may redirect it."""
        env = {key: value for key, value in os.environ.items() if not key.startswith("OUROBOROS_")}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo_dir), env.get("PYTHONPATH", "")]))
        env["PYTHONUNBUFFERED"] = "1"
        if self.data_root is not None:
            env["OUROBOROS_DATA_DIR"] = str(self.data_root)  # the CLI proves a loopback server by this root's record
        for key in ("no_proxy", "NO_PROXY"):
            env[key] = ",".join(filter(None, [env.get(key, ""), urlsplit(self.base_url).hostname]))
        return env

    def finish(self) -> None:
        """Read the server once more (its settings can move while tasks run), then stop the run's own one."""
        try:
            if self.asked is not None:
                from devtools.benchmarks.common import run_profile

                served: dict[str, Any] = {}
                seen = self._observe(self.asked, served)
                self.record["server_observation_at_end"] = {
                    "available": seen["available"], "mismatches": seen["mismatches"],
                    "running_context_mode": seen.get("running_context_mode", "unknown"),
                    "changed": run_profile.settings_changed(self.served, served)}
        finally:
            if self.server is not None:
                self.record["server_stop_unconfirmed"] = len(self.server.stop())
