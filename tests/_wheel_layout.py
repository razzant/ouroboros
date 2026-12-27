"""What the wheel carries, read from its two declarations without building it.

``pyproject.toml`` selects folders for hatchling and ``packaging/wheel/build_hook.py`` lists the root files. The default
lane checks this answer; ``tests/system_e2e/test_installed_package.py`` compares it with a wheel it builds.
"""
from __future__ import annotations

import ast
import fnmatch
import functools
import os
import pathlib
import subprocess

try:
    import tomllib
except ImportError:  # Python 3.10: pytest brings tomli
    import tomli as tomllib

REPO = pathlib.Path(__file__).resolve().parents[1]
HOOK = REPO / "packaging" / "wheel" / "build_hook.py"
BODY = "_ouroboros_body"


@functools.cache
def wheel_target() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]["targets"]["wheel"]


@functools.cache
def root_files() -> tuple[str, ...]:
    """The hook's own list, read as text: hatchling is a build dependency, not a test one."""
    tree = ast.parse(HOOK.read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and node.targets[0].id == "ROOT_FILES")


@functools.cache
def source_files() -> frozenset[str]:
    """Every file of this checkout that Git does not ignore; hatchling reads the same ``.gitignore``."""
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO,
                            check=True, capture_output=True).stdout
    return frozenset(name for name in map(os.fsdecode, listed.split(b"\0")) if name and (REPO / name).is_file())


def _matches(pattern: str, rel: str) -> bool:
    """The anchored forms this project writes: a folder ``/x/``, a file ``/x`` and one folder's glob ``/x/*.md``."""
    assert pattern.startswith("/"), f"{pattern!r} is not anchored at the repository root"
    path = pattern[1:]
    if path.endswith("/"):
        return rel.startswith(path)
    return rel.count("/") == path.count("/") and fnmatch.fnmatchcase(rel, path)


@functools.cache
def wheel_payload() -> frozenset[str]:
    """The checkout-relative files the wheel's body carries."""
    target = wheel_target()
    selected = {rel for rel in source_files() if any(_matches(p, rel) for p in target["include"])
                and not any(_matches(p, rel) for p in target.get("exclude", ()))}
    return frozenset(selected | set(root_files()))
