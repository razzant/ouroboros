"""A tool registry under a fake home: production-shaped ``home/Ouroboros/repo`` and ``data`` beside
``home/Desktop``, with child processes bound to that home. Shared by the modules that drive public tools there."""
import pathlib

from ouroboros.tools.registry import ToolRegistry


def _registry_under_fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    repo = home / "Ouroboros" / "repo"
    data = home / "Ouroboros" / "data"
    desktop = home / "Desktop"
    repo.mkdir(parents=True)
    data.mkdir(parents=True)
    desktop.mkdir(parents=True)
    monkeypatch.setattr(pathlib.Path, "home", lambda: home)
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry._ctx.task_id = "task1"
    from ouroboros.tools import shell

    original_env = shell._shell_env_for_cwd

    def fixture_child_env(ctx, cwd):
        return {**original_env(ctx, cwd), "HOME": str(home), "USERPROFILE": str(home),
                "OUROBOROS_DATA_DIR": str(data), "OUROBOROS_SETTINGS_PATH": str(data / "settings.json")}

    # Bind the process environment without moving the parent pytest live-data
    # guard onto this fixture's production-shaped home/Ouroboros/data tree.
    monkeypatch.setattr(shell, "_shell_env_for_cwd", fixture_child_env)
    child_env = shell._shell_env_for_cwd(registry._ctx, registry._ctx.task_drive_root())
    assert child_env["HOME"] == child_env["USERPROFILE"] == str(home)
    assert child_env["OUROBOROS_DATA_DIR"] == str(data)
    assert child_env["OUROBOROS_SETTINGS_PATH"] == str(data / "settings.json")
    return registry, repo, data, desktop
