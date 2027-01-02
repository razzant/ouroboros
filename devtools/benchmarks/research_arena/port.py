"""The Inspect port the launchers drive: its pinned checkout, its own Python and the questions put to it."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
from collections.abc import Iterable, Mapping
from typing import Any

from devtools.benchmarks.research_arena import pins

HERE = pathlib.Path(__file__).resolve().parent
SOLVER = HERE / "inspect_solver" / "ouroboros_solver.py"
TOOL = HERE / "inspect_solver" / "port_tool.py"
_ASK_SEC = 3600  # a first question may download the port's upstream checkout and the runs it names
# Start from the host facilities the port needs. Provider SDKs use different names for endpoint
# overrides, so inheriting the rest of the caller's environment would make comparisons unreliable.
_HOST = {
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
    "HF_HOME", "HF_TOKEN", "HF_HUB_OFFLINE", "RESEARCHARENA_UPSTREAM_CACHE",
    "DOCKER_CONFIG", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
}
_KEY_NAMES = {"grok": "XAI_API_KEY", "mockllm": ""}


class PortError(RuntimeError):
    """The port cannot be used as it stands, or could not answer."""


def key_names(model: str) -> tuple[str, ...]:
    """The environment variable an Inspect model id reads its key from; none for the mock model."""
    provider, _, rest = model.partition("/")
    if provider == "openai-api":  # Inspect's generic compatible provider: openai-api/<service>/<model>
        return (rest.partition("/")[0].upper().replace("-", "_") + "_API_KEY",)
    if model.startswith("openai/azure/"):
        return ("AZURE_OPENAI_API_KEY",)
    name = _KEY_NAMES.get(provider, re.sub(r"\W", "_", provider).upper() + "_API_KEY")
    return (name,) if name else ()


def environment(environ: Mapping[str, str], keys: Iterable[str] = ()) -> dict[str, str]:
    """The caller's environment without its secrets, but for ``keys``, and without what could change the eval.

    Inspect reads an option it is not given from ``INSPECT_*`` and a provider's address from ``*_BASE_URL``,
    and its log does not say so; a launch's options are in its manifest alone."""
    kept = {name: value for name, value in environ.items() if name in _HOST}
    return {**kept, **{name: environ[name] for name in keys if environ.get(name)}}


class Port:
    """A checkout of the port at the pinned commit, with the environment ``uv sync`` made in it."""

    def __init__(self, checkout: str | pathlib.Path) -> None:
        self.checkout = pathlib.Path(checkout).expanduser().resolve()
        self.python = self.checkout / ".venv" / "bin" / "python"

    def _git(self, *args: str) -> str:
        done = subprocess.run(["git", "-C", str(self.checkout), *args], capture_output=True, text=True, timeout=60)
        if done.returncode:
            raise PortError(f"{self.checkout} is no readable Git checkout: {done.stderr.strip()[:300]}")
        return done.stdout.strip()

    def check(self) -> None:
        """Refuse a checkout that is not the pinned one: what it measures would have another meaning."""
        if (head := self._git("rev-parse", "HEAD")) != pins.PORT_COMMIT:
            raise PortError(f"{self.checkout} is at {head}; this adapter is pinned to {pins.PORT_COMMIT}")
        if edited := self._git("status", "--porcelain", "--untracked-files=no"):
            raise PortError(f"{self.checkout} has local edits: {edited.splitlines()[0]}")
        if not self.python.exists():
            raise PortError(f"{self.python} is missing: run `uv sync --locked` in {self.checkout}")
        installed = self.ask("versions", {"packages": list(pins.PORT_PACKAGES)})
        if installed != pins.PORT_PACKAGES:
            raise PortError(f"the port's environment has {installed}, its lock {pins.PORT_PACKAGES}: run `uv sync --locked`")

    def ask(self, question: str, request: Mapping[str, Any]) -> dict[str, Any]:
        """One answer of ``port_tool.py``, which runs in the port's environment with no key at hand."""
        try:
            done = subprocess.run([str(self.python), "-I", str(TOOL), question], input=json.dumps(request), text=True,
                                  capture_output=True, timeout=_ASK_SEC, cwd=self.checkout, env=environment(os.environ))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PortError(f"the port did not answer {question!r}: {type(exc).__name__}: {exc}") from exc
        if done.returncode:
            raise PortError(f"the port refused {question!r}: {(done.stderr.strip().splitlines() or ['no reason'])[-1][:1000]}")
        return json.loads(done.stdout)

    def inspect(self, *args: str) -> list[str]:
        """An ``inspect`` command line. ``-I`` keeps the caller's Python path and folder out of it."""
        return [str(self.python), "-I", str(HERE / "inspect_entry.py"), *args]
