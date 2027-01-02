"""What of this checkout enters a task container, and the record that identifies it.

The container gets the product as its own wheel ships it. Benchmark code, its methodology and the tests stay out:
the agent could otherwise read what we wrote about the very task it is measured on.
"""

from __future__ import annotations

import ast
import os
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

from devtools.benchmarks.common.manifests import repo_provenance

CONTAINER_SRC = "/opt/ouroboros-src"
#: The trial's own tools: a folder beside the product, emptied before the task is submitted.
CONTAINER_HELPERS = "/opt/ouroboros-bench"
INSTALLER = "devtools/benchmarks/harbor_agent/container_install.sh"
#: Everything of ours that runs in a container, taken once for each trial: the installer, the two scripts that run beside the
#: trial's logs, and every module that ``container_profile`` loads to read the server from inside.
HELPERS = (
    INSTALLER, "devtools/__init__.py", "devtools/benchmarks/__init__.py",
    *(f"devtools/benchmarks/harbor_agent/{name}.py" for name in ("__init__", "container_task_runner", "atif", "container_profile")),
    *(f"devtools/benchmarks/common/{name}.py" for name in ("__init__", "manifests", "run_profile", "secrets", "server_runner")),
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _secret_shaped_source_name(name: str) -> bool:
    lower = name.lower()
    secret_extensions = (".json", ".yaml", ".yml", ".toml", ".ini", ".txt")
    if lower.startswith(".env") or lower.endswith(".env") or ".env." in lower:
        return True
    if lower.endswith((".key", ".pem", ".pfx", ".p12")):
        return True
    if lower in {".git-credentials", ".netrc", ".npmrc", ".pypirc", "id_ed25519", "id_rsa"}:
        return True
    if lower in {"credentials.json", "token.json", "secrets.json", "secrets.yaml", "secrets.yml", "secrets.toml"}:
        return True
    if any(token in lower for token in ("secret", "credential", "token", "service-account")):
        return lower.endswith(secret_extensions)
    return False


def _wheel_lists(source: Path) -> tuple[list[str], list[str]]:
    """What the wheel takes and leaves out, from its two declarations here, plus the wheel build files."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    wheel = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]["targets"]["wheel"]
    hook = wheel["hooks"]["custom"]["path"]
    root_files = next(ast.literal_eval(node.value) for node in ast.parse((source / hook).read_text(encoding="utf-8")).body
                      if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ROOT_FILES")
    return [*wheel["include"], *root_files, hook, "packaging/wheel/ouroboros.pth"], list(wheel.get("exclude", ()))


def copy_product(source: Path, target: Path) -> None:
    """The product alone. A listed path that the checkout lacks fails the trial before its container is touched."""
    taken, left_out = _wheel_lists(source)
    for pattern in taken:
        found = sorted(source.glob(pattern.strip("/")))
        if not found:
            raise FileNotFoundError(f"this checkout has no {pattern}, which its wheel ships")
        for path in found:
            copy_clean_source(path, target / path.relative_to(source))
    for name in left_out:
        path = target / name.strip("/")
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)


def copy_helpers(source: Path, target: Path) -> None:
    for name in HELPERS:
        copy_clean_source(source / name, target / name)


def copy_clean_source(source: Path, target: Path) -> None:
    """One file or folder without repositories, caches, runtime data and files that look like credentials."""
    excluded_dirs = {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "data",
        "data_evaluated",
        "dist",
        "node-standalone",
        "node_modules",
        "python-standalone",
        "venv",
    }
    excluded_suffixes = {".pyc", ".pyo"}
    excluded_names = {
        ".DS_Store",
        ".env.example",
        ".release_notes.md",
        "repo.bundle",
        "repo_bundle_manifest.json",
    }

    def ignore(_: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            if name in excluded_dirs or name in excluded_names:
                ignored.add(name)
                continue
            if _secret_shaped_source_name(name):
                ignored.add(name)
                continue
            if any(name.endswith(suffix) for suffix in excluded_suffixes):
                ignored.add(name)
        return ignored

    if source.is_dir():
        shutil.copytree(source, target, ignore=ignore, symlinks=True)
    elif not ignore("", [source.name]):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)


def tree_digest(root: Path) -> dict[str, Any]:
    digest = sha256()
    file_count = 0
    symlink_count = 0
    byte_count = 0
    for path in sorted(root.rglob("*"), key=lambda item: str(item.relative_to(root))):
        rel = str(path.relative_to(root)).replace(os.sep, "/")
        if path.is_symlink():
            symlink_count += 1
            digest.update(f"L\0{rel}\0{os.readlink(path)}\0".encode("utf-8", errors="replace"))
            continue
        if not path.is_file():
            continue
        file_count += 1
        size = path.stat().st_size
        byte_count += int(size)
        digest.update(f"F\0{rel}\0{size}\0".encode("utf-8", errors="replace"))
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return {
        "sha256": digest.hexdigest(),
        "files": file_count,
        "symlinks": symlink_count,
        "bytes": byte_count,
    }


def source_copy_provenance(source: Path, copied_tree: Path | None = None) -> dict[str, Any]:
    provenance = repo_provenance(source)
    provenance["copy_policy"] = {
        "schema": "ouroboros.benchmark.source_copy.v2",
        "copied": "what the wheel ships (pyproject.toml) and its build files",
        "git_dir_copy_allowed": False,
        "runtime_data_copy_allowed": False,
        "secret_shaped_file_copy_allowed": False,
        "copy_target": CONTAINER_SRC,
    }
    if copied_tree is not None:
        provenance["copied_tree"] = tree_digest(copied_tree)
    return provenance
