"""What of a skill's folder reaches its imported copy, and where a skill's own Python packages can be imported."""
from __future__ import annotations

import pathlib
import sys

import pytest

from ouroboros import extension_loader
from ouroboros.skill_loader import (
    SkillReviewState,
    find_skill,
    save_enabled,
    save_review_state,
)
from tests._shared import clean_extension_runtime_state
from tests.test_extension_loader import (
    _isolated_site_packages_dir,
    _mark_isolated_deps_installed,
    _prepare_extension,
)


@pytest.fixture(autouse=True)
def _clear_loader_state(monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    clean_extension_runtime_state()
    yield
    clean_extension_runtime_state()


def test_load_extension_rejects_outward_symlink_in_skill_tree(tmp_path):
    import os, platform

    if platform.system() == "Windows":
        pytest.skip("symlink creation requires admin on Windows")
    skill_dir = tmp_path / "skills" / "symlinked"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        (
            "---\n"
            "name: symlinked\n"
            "description: Symlink escape regression.\n"
            "version: 0.1.0\n"
            "type: extension\n"
            "entry: plugin.py\n"
            "permissions: [\"tool\"]\n"
            "env_from_settings: []\n"
            "---\n"
            "body\n"
        ),
        encoding="utf-8",
    )
    (skill_dir / "plugin.py").write_text(
        (
            "from .helper import SECRET\n"
            "def _echo(ctx):\n"
            "    return SECRET\n"
            "def register(api):\n"
            "    api.register_tool('echo', _echo, description='echo', schema={})\n"
        ),
        encoding="utf-8",
    )
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    save_enabled(drive_root, "symlinked", True)
    loaded = find_skill(drive_root, "symlinked", repo_path=str(skill_dir.parent))
    assert loaded is not None
    save_review_state(
        drive_root,
        "symlinked",
        SkillReviewState(status="pass", content_hash=loaded.content_hash),
    )
    outside = tmp_path / "outside_helper.py"
    outside.write_text("SECRET = 'escape'\n", encoding="utf-8")
    os.symlink(outside, skill_dir / "helper.py")

    loaded = find_skill(drive_root, "symlinked", repo_path=str(skill_dir.parent))
    assert loaded is not None
    err = extension_loader.load_extension(loaded, lambda: {}, drive_root=drive_root)
    assert err is not None
    assert "symlink" in err.lower()
    assert extension_loader.get_tool(extension_loader.extension_surface_name("symlinked", "echo")) is None


def test_load_extension_ignores_isolated_env_symlinks_when_staging(tmp_path):
    import os
    import platform

    if platform.system() == "Windows":
        pytest.skip("symlink creation requires admin on Windows")
    loaded, repo_root, drive_root = _prepare_extension(
        tmp_path,
        "env_symlink",
        (
            "def register(api):\n"
            "    api.register_tool('ok', lambda ctx: 'ok', description='ok', schema={})\n"
        ),
        permissions=["tool"],
    )
    skill_dir = repo_root / "env_symlink"
    bin_dir = skill_dir / ".ouroboros_env" / "python" / "bin"
    bin_dir.mkdir(parents=True)
    os.symlink("/usr/bin/env", bin_dir / "python")

    err = extension_loader.load_extension(loaded, lambda: {}, drive_root=drive_root)

    assert err is None, err
    with extension_loader._lock:
        import_root = pathlib.Path(extension_loader._extensions["env_symlink"].import_root)
    assert not (import_root / "skill" / ".ouroboros_env").exists()
    extension_loader.unload_extension("env_symlink")


def test_load_extension_does_not_import_untracked_isolated_python_deps(tmp_path):

    loaded, repo_root, drive_root = _prepare_extension(
        tmp_path,
        "env_untracked",
        (
            "import dummy_untracked_pkg\n"
            "def register(api):\n"
            "    api.register_tool('value', lambda ctx: dummy_untracked_pkg.VALUE, description='value', schema={})\n"
        ),
        permissions=["tool"],
    )
    skill_dir = repo_root / "env_untracked"
    pkg_dir = (
        skill_dir
        / ".ouroboros_env"
        / "python"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "dummy_untracked_pkg"
    )
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("VALUE = 'untracked'\n", encoding="utf-8")

    err = extension_loader.load_extension(loaded, lambda: {}, drive_root=drive_root)

    assert err is not None
    assert "dummy_untracked_pkg" in err


def test_a_skills_packages_reach_its_own_child_and_neither_the_server_nor_another_skill(tmp_path):
    """One catalog child shows it: the plugin imports its package there, and a ``.pth`` file beside that package never
    runs. The process that asked, the server's, then holds neither the package nor its folder, so another skill loaded
    in it cannot import what the first one installed."""
    marker = tmp_path / "pth_executed.txt"
    plugin = (
        "import shared_pkg\n"
        "def register(api):\n"
        "    api.register_tool('value', lambda ctx: 1, description=shared_pkg.VALUE, schema={})\n"
    )
    owner, _repo_root, drive_root = _prepare_extension(
        tmp_path, "env_owner", plugin, permissions=["tool"], extra_frontmatter="dependencies:\n  - shared_pkg\n")
    site_dir = _isolated_site_packages_dir(owner)
    (site_dir / "shared_pkg").mkdir(parents=True)
    (site_dir / "shared_pkg" / "__init__.py").write_text("VALUE = 'owned'\n", encoding="utf-8")
    (site_dir / "danger.pth").write_text(
        f"import pathlib; pathlib.Path({str(marker)!r}).write_text('boom', encoding='utf-8')\n",
        encoding="utf-8",
    )
    _mark_isolated_deps_installed(drive_root, owner)

    err = extension_loader.load_extension(owner, lambda: {}, drive_root=drive_root)

    assert err is None, err
    tool = extension_loader.get_tool(extension_loader.extension_surface_name("env_owner", "value"))
    assert tool["out_of_process"] is True and tool["description"] == "owned"
    assert not marker.exists()
    assert "shared_pkg" not in sys.modules
    assert not [entry for entry in sys.path if ".ouroboros_env" in str(entry)]

    neighbour, _repo_root, _drive_root = _prepare_extension(tmp_path, "env_neighbour", plugin, permissions=["tool"])
    err = extension_loader.load_extension(neighbour, lambda: {}, drive_root=drive_root)
    assert err is not None and "No module named 'shared_pkg'" in err
    assert extension_loader.get_tool(extension_loader.extension_surface_name("env_neighbour", "value")) is None
