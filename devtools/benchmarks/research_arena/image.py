"""The container image a sample runs in: the benchmark's own, plus this checkout under /opt/ouroboros.

An agent can read everything in its container, its own source included. The copied source therefore leaves
out ``tests/`` and all of ``devtools/`` but the shared modules the launch program imports, and a copy that
still names the benchmark anywhere is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover - the 3.10 venv ships tomli
    import tomli as tomllib

from devtools.benchmarks.common.run_profile import clone_checkout

HERE = pathlib.Path(__file__).resolve().parent
RECIPE = HERE / "container" / "Dockerfile"
LAUNCH = HERE / "container" / "launch.py"
# No part of a running installation: the website, the phone application, and above all the tests and
# operator tools, which hold this adapter and every other benchmark.
LEFT_OUT = ("tests", "devtools", "site", "android")
SHARED = tuple(f"devtools/benchmarks/common/{name}.py" for name in (
    "__init__", "manifests", "model_slots", "run_profile", "secrets", "server_runner"))
PACKAGES = ("devtools/__init__.py", "devtools/benchmarks/__init__.py")
NAMES_THE_BENCHMARK = re.compile(rb"research[\s_-]{0,2}arena", re.IGNORECASE)
_BUILD_SEC = 3600


class ImageError(RuntimeError):
    """The image could not be prepared or built."""


def _git(source: pathlib.Path, *args: str, data: bytes | None = None, **env: str) -> str:
    done = subprocess.run(["git", "-C", str(source), *args], input=data, capture_output=True, timeout=300,
                          env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, **env})
    if done.returncode:
        raise ImageError(f"git {args[0]} failed: {done.stderr.decode('utf-8', 'replace').strip()[:400]}")
    return done.stdout.decode("utf-8").strip()


def named_in(source: pathlib.Path) -> list[str]:
    """Files under ``source`` whose path or content names the benchmark."""
    found = []
    for path in sorted(p for p in source.rglob("*") if p.is_file() and ".git" not in p.relative_to(source).parts):
        name = path.relative_to(source).as_posix()
        if NAMES_THE_BENCHMARK.search(name.encode()) or NAMES_THE_BENCHMARK.search(path.read_bytes()):
            found.append(name)
    return found


def copy_source(repo: pathlib.Path, source: pathlib.Path) -> str:
    """``repo``'s commit with its tracked edits as a source tree of its own; returns the new root commit.

    The runtime attests the Git commit it starts from. A copy that lacks files cannot carry the original
    commit, so it gets one made of its content alone: the same source always gives the same id."""
    clone_checkout(repo, source)
    shared = {name: (source / name).read_bytes() for name in (*PACKAGES, *SHARED)}
    for name in (".git", *LEFT_OUT):
        shutil.rmtree(source / name, ignore_errors=True)
    for name, content in shared.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(content)
    if named := named_in(source):
        raise ImageError("the source for the container names the benchmark: " + ", ".join(named[:10]))
    version = (source / "VERSION").read_text(encoding="utf-8").strip()
    _git(source, "init", "-q", "-b", "ouroboros")
    _git(source, "add", "-f", "-A", ".")
    who = {"NAME": "Ouroboros", "EMAIL": "source@localhost", "DATE": "2026-01-01T00:00:00Z"}
    commit = _git(source, "commit-tree", _git(source, "write-tree"), data=f"Ouroboros {version}\n".encode(),
                  **{f"GIT_{role}_{key}": value for role in ("AUTHOR", "COMMITTER") for key, value in who.items()})
    _git(source, "update-ref", "refs/heads/ouroboros", commit)
    return commit


def _docker(*args: str, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ImageError(f"docker {args[0]}: {type(exc).__name__}: {exc}") from exc


def image_id(reference: str) -> str:
    """The local image's id, ``""`` when this Docker host does not have it."""
    done = _docker("image", "inspect", "--format", "{{.Id}}", reference)
    return done.stdout.strip() if done.returncode == 0 else ""


def build(repo: pathlib.Path, *, base: str, toolchain: str, repository: str, owner: str, platform: str,
          log: pathlib.Path) -> dict[str, Any]:
    """The image for ``repo`` on ``base``, built unless this Docker host already has it.

    Its tag is a digest of everything that goes in, so a changed source, recipe or base is another image."""
    with tempfile.TemporaryDirectory(prefix="ouroboros-image-") as folder:
        context = pathlib.Path(folder)
        commit = copy_source(repo, context / "source")
        shutil.copyfile(RECIPE, context / "Dockerfile")
        shutil.copyfile(LAUNCH, context / "launch.py")
        project = tomllib.loads((context / "source" / "pyproject.toml").read_text(encoding="utf-8"))
        uv = str(project["tool"]["uv"]["required-version"]).lstrip("=")
        inputs = {"base": base, "toolchain": toolchain, "owner": owner, "uv": uv, "source": commit, "platform": platform,
                  **{name: hashlib.sha256((context / name).read_bytes()).hexdigest()
                     for name in ("Dockerfile", "launch.py")}}
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        reference = f"{repository}:{digest[:16]}"
        built = not image_id(reference)
        if built:
            target = ("--platform", platform) if platform else ()
            done = _docker("build", *target, "--tag", reference, "--build-arg", f"BASE={base}",
                           "--build-arg", f"TOOLCHAIN={toolchain}", "--build-arg", f"UV_VERSION={uv}",
                           "--build-arg", f"OWNER={owner}", str(context), timeout=_BUILD_SEC)
            log.write_text(done.stdout + done.stderr, encoding="utf-8")
            if done.returncode:
                raise ImageError(f"docker build failed with {done.returncode}; its output is in {log}")
        return {"reference": reference, "id": image_id(reference), "built_now": built,
                "runtime_commit": commit, "inputs": inputs}
