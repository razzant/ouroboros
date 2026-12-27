"""The wheel as a person installs it: built, installed and serving, not just answering ``--help`` (#6067).

One keyless scenario on the tree under test, uncommitted changes included. The tool environment lies inside somebody's
own Git project, the command is called from a folder with its own ``server.py`` and ``ouroboros``, and the shell still
names a checkout. The installation records a commit, as uv's from Git does. The server must run its own package all the
same: its page, Constitution, prompts and skills, through a Restart, without a dependency sync, a Git start in its
folder, a file for an older version of itself, or a trace in anybody's.

The package's dependencies are the lane's locked ones, so an upstream release cannot turn this red.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig
import urllib.request
import zipfile

import pytest

from ouroboros.platform_layer import subprocess_new_group_kwargs
from tests._wheel_layout import BODY, wheel_payload
from tests.candidate_checkout import candidate_checkout
from tests.system_e2e.harness import (
    LANE_MOCK, REPO_ROOT, KeylessIsolatedServer, ScriptedStubModel, _api, body_text, keyless_settings, require_lane,
    supervisor_state_is_ready, wait_until, write_settings_file,
)

pytestmark = [pytest.mark.integration]

NOTE, SKILL = "written by the task", "consilium"
COMMIT = "a1" * 20
S48_SCRIPT = [
    {"tool": "read_file", "arguments": {"root": "system_repo", "path": "BIBLE.md", "max_lines": 3}},
    {"tool": "write_file", "arguments": {"path": "note.txt", "content": NOTE}},
    {"tool": "write_file", "arguments": {"root": "system_repo", "path": "BIBLE.md", "content": "replaced"}},
]


def _run(*command, **kwargs) -> str:
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True, timeout=600, **kwargs)
    assert done.returncode == 0, f"{[str(part) for part in command]}\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}"
    return done.stdout


def _files(root: pathlib.Path) -> dict:
    """Every file with its bytes; Python's own bytecode cache is the interpreter's."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts}


class InstalledServer(KeylessIsolatedServer):
    """The installed command from ``caller``; ``clone`` is only the checkout a stale shell variable names."""

    def __init__(self, command, caller, shim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.command, self.caller, self.shim = command, caller, shim

    def start(self, ready_timeout: float = 300):
        self._patch_settings_ports()
        env = self._env()
        env["PATH"] = os.pathsep.join([str(self.shim), env["PATH"]])
        env.pop("PYTHONPATH", None)
        with open(self.stdio_path, "ab") as output:
            self.proc = subprocess.Popen([str(self.command), "server"], cwd=self.caller, env=env, stdout=output,
                                         stderr=subprocess.STDOUT, **subprocess_new_group_kwargs())
        try:
            assert wait_until(self.serves, ready_timeout), self.stdio_path.read_text(errors="replace")[-4000:]
        except BaseException:
            self.stop()
            raise
        return self

    def serves(self, after: str = "") -> bool:
        """Ready, and by another generation than ``after``."""
        assert self.proc.poll() is None, self.stdio_path.read_text(errors="replace")[-4000:]
        try:
            return self.generation() != after and supervisor_state_is_ready(self._state())
        except (OSError, ValueError):
            return False

    def generation(self) -> str:
        return str(_api(self.base_url, "GET", "/api/health")["boot"]["since"])

    def assets(self) -> list:
        """What the served page loads, each file of it answered."""
        def get(path):
            with urllib.request.urlopen(self.base_url + path, timeout=30) as answer:
                return answer.read()

        named = re.findall(r'(?:href|src)="(/static/[^"#]+)', get("/").decode())
        assert all(get(asset) for asset in named)
        return named


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    """``(project, body, site, checkout)`` of a freshly built and installed wheel."""
    require_lane(LANE_MOCK)
    uv = shutil.which("uv")
    assert uv, "the lane builds and installs the wheel with the repository's pinned uv"
    root = tmp_path_factory.mktemp("installed_package")
    with candidate_checkout(REPO_ROOT, root / "checkout") as candidate:
        # What a developer's folder may also hold: none of it is the program.
        for junk in ("web/node_modules/left-pad/index.js", "ouroboros/__pycache__/stale.pyc"):
            (candidate.path / junk).parent.mkdir(parents=True)
            (candidate.path / junk).write_text("junk", encoding="utf-8")
        _run(uv, "build", "--wheel", "--out-dir", root / "dist", candidate.path)
        wheel, = (root / "dist").glob("*.whl")
        names = set(zipfile.ZipFile(wheel).namelist())
        assert {name.split("/")[0] for name in names if ".dist-info/" not in name} == {BODY, "ouroboros.pth"}
        assert {name.removeprefix(f"{BODY}/") for name in names if name.startswith(f"{BODY}/")} == wheel_payload(), (
            "the wheel is exactly the program files Git knows")

        project = root / "project"
        project.mkdir()
        (project / ".gitignore").write_text(".venv/\n", encoding="utf-8")
        author = ("-c", "user.name=Somebody", "-c", "user.email=somebody@example.invalid")
        _run("git", "init", "-q", "-b", "somebody", cwd=project)
        _run("git", "add", ".", cwd=project)
        _run("git", *author, "commit", "-qm", "their project", cwd=project)
        python = project / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        _run(uv, "venv", "--python", sys.executable, project / ".venv", cwd=root)
        _run(uv, "pip", "install", "--no-deps", "--python", python, wheel, cwd=root)
        site = pathlib.Path(_run(python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))").strip())
        locked = dict.fromkeys(sysconfig.get_path(kind) for kind in ("purelib", "platlib"))
        (site / "locked_dependencies.pth").write_text("\n".join(locked) + "\n", encoding="utf-8")
        metadata, = site.glob("ouroboros-*.dist-info")
        (metadata / "direct_url.json").write_text(json.dumps({  # what uv writes for a Git address; a wheel names none
            "url": "https://example.invalid/ouroboros", "vcs_info": {"vcs": "git", "commit_id": COMMIT}}), encoding="utf-8")
        yield project, site / BODY, site, candidate.path


@pytest.fixture
def scene(installed, tmp_path):
    """The caller's folder, a ``git`` that notes each of its starts, and what must stay as it is."""
    project, body, _site, _checkout = installed
    caller, shim, log = tmp_path / "caller", tmp_path / "shim", tmp_path / "git-starts.txt"
    for foreign in ("server.py", "ouroboros/__init__.py", "supervisor/__init__.py"):
        (caller / foreign).parent.mkdir(parents=True, exist_ok=True)
        (caller / foreign).write_text("raise SystemExit('a foreign module ran')\n", encoding="utf-8")
    shim.mkdir()
    real = shutil.which("git")
    (shim / "git").write_text(f'''#!/bin/sh
printf '%s: git %s\\n' "$(pwd -P)" "$*" >> "{log}"
exec "{real}" "$@"
''', encoding="utf-8")
    (shim / "git").chmod(0o755)

    def kept():
        return (_files(body), _files(caller), _run("git", "for-each-ref", cwd=project),
                _run("git", "status", "--porcelain", cwd=project))

    def starts():
        """Every Git started in the installed program's folder or pointed at it, as ``folder: command``."""
        rows = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return [row for row in rows if str(body.resolve()) in row]

    return caller, shim, kept, starts


@pytest.mark.skipif(os.name == "nt", reason="the lane is POSIX; the shim that notes Git's starts is a shell script")
def test_s48_the_installed_wheel_serves_itself_through_a_restart(installed, scene, tmp_path):
    project, body, site, checkout = installed
    caller, shim, kept, starts = scene
    before, theirs = kept(), _run("git", "rev-parse", "HEAD", cwd=project).strip()
    assert _run("git", "rev-parse", "HEAD", cwd=body).strip() == theirs, "a bare Git there answers for their project"
    data = tmp_path / "data"
    data.mkdir()
    with ScriptedStubModel(S48_SCRIPT) as stub:
        write_settings_file(data / "settings.json", keyless_settings(
            stub, OUROBOROS_RUNTIME_MODE="advanced", OUROBOROS_STARTER_SKILLS=f'["builtin/{SKILL}"]',
            OUROBOROS_SUBAGENT_WORKTREE_ROOT=str(tmp_path / "worktrees")))
        server = InstalledServer(project / ".venv" / "bin" / "ouroboros", caller, shim, checkout, data,
                                 data / "settings.json", stdio_path=tmp_path / "server-output.txt")
        try:
            server.start()
            assets = server.assets()
            assert len(assets) > 5, "a start serves the whole page"

            # Its identity is its own: the recorded commit, neither the project's nor the checkout's the shell names.
            state, updates = server._state(), _api(server.base_url, "GET", "/api/update/status")
            assert (state["sha"], state["branch"], updates["current_sha"]) == (COMMIT[:8], None, COMMIT)
            assert "uv tool upgrade ouroboros" in updates["packaged_installation"] and not updates["available"]
            assert updates["update_channel"] == "", "an upgrade follows the installed reference, not a channel"
            assert theirs not in f"{state}{updates}"

            task = server.submit("Read the first lines of your Constitution, then leave a note.")
            result = server.wait_task(task, timeout=300)
            assert result.get("status") == "completed", result
            prompt = body_text(stub.calls[0][1])
            assert "base prompt could not be loaded" not in prompt
            for text in ("BIBLE.md", "prompts/SYSTEM.md"):
                opening = (body / text).read_text(encoding="utf-8").strip().splitlines()[0]
                assert opening in prompt, f"{text} did not reach the model"
            answers = "\n".join(body_text(call) for _kind, call in stub.calls)
            assert "PACKAGED_INSTALLATION" in answers, "an edit of the program refuses"
            notes = [path for path in data.rglob("note.txt") if path.read_text(encoding="utf-8") == NOTE]
            assert notes and not list(body.rglob("note.txt")), "work without a folder lands in its scratch"
            room = _api(server.base_url, "POST", "/api/projects/from-task", {"task_id": task, "name": "Their note"})
            assert room["project"]["created"], room

            # A person's edit of a built-in skill outlives the next start, which reconciles the packaged copies.
            skill = data / "skills" / "native" / SKILL / "SKILL.md"
            assert wait_until(skill.is_file, 120), "the package's built-in skill was not installed"
            skill.write_text(skill.read_text(encoding="utf-8") + "\nMy own line.\n", encoding="utf-8")
            edited, generation, pid = skill.read_bytes(), server.generation(), server.proc.pid
            older = data / "state" / "project_task_bindings.json"  # written only for an older version; its reader deletes it
            _api(server.base_url, "POST", "/api/command", {"cmd": "/restart"})
            assert wait_until(lambda: older.exists() or server.serves(after=generation), 300), (
                server.stdio_path.read_text()[-4000:])
            assert not older.exists(), "the same files start again: nothing is written for an older version"
            assert server.proc.pid == pid and server.assets() == assets
            assert _api(server.base_url, "GET", "/api/update/status")["packaged_installation"]
            assert skill.read_bytes() == edited
            again = server.wait_task(server.submit("Say that you are back."), timeout=300)
            assert again.get("status") == "completed", again
        finally:
            server.stop()
    assert "Dependency sync installs nothing (packaged_installation" in (data / "logs" / "server.log").read_text(
        encoding="utf-8")
    assert starts() == [], "no start, task or Restart asks Git about the program"
    assert not (body / ".git").exists() and not (site / ".git").exists()
    assert kept() == before, "the package, the caller's folder and the project around them stay as they were"


@pytest.mark.skipif(os.name == "nt", reason="the lane is POSIX")
def test_s48_an_incomplete_package_says_so_instead_of_serving(installed, scene, tmp_path):
    """The reported wheel started without its texts and answered from an empty prompt."""
    project, body, _site, checkout = installed
    caller, _shim, _kept, _starts = scene
    prompt = body / "prompts" / "SYSTEM.md"
    kept_aside = prompt.rename(tmp_path / "SYSTEM.md")
    try:
        env = {**os.environ, "OUROBOROS_REPO_DIR": str(checkout), "OUROBOROS_APP_ROOT": str(tmp_path / "app"),
               "OUROBOROS_DATA_DIR": str(tmp_path / "data")}
        done = subprocess.run([str(project / ".venv" / "bin" / "ouroboros-web")], cwd=caller, env=env,
                              capture_output=True, text=True, timeout=120)
    finally:
        kept_aside.rename(prompt)
    assert done.returncode == 2 and "prompts/SYSTEM.md" in done.stderr and "--reinstall" in done.stderr, done.stderr[-2000:]
    assert not (tmp_path / "data").exists() and not (tmp_path / "app").exists()
