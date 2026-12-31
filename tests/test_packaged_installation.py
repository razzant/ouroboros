"""An installed Python package serves itself: its files are its installer's and lie in no history of ours (#6067).

The scene is the hard one: the tool environment lives inside somebody's own Git project, which ignores it. Git started
in the program's folder would answer for that project, so Ouroboros starts none there (the ``package`` fixture fails a
test that does), and no door may take the project for Ouroboros's body or leave a trace in either. Each rule has its
control on an ordinary checkout.
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import deployment_policy, launch_roots, work_domain
from ouroboros.launch_roots import PACKAGE_FOLDER, PACKAGED_ESSENTIALS
from supervisor import git_ops, git_ops_reset
from tests._restart_saved_work_helpers import accept, runtime  # noqa: F401 -- fixture
from tests._settings_http import settings_app
from tests.body_candidate_support import git, isolate, make_ctx, make_serving

COMMIT = "a1" * 20
EARLIER = {"current_branch": "ouroboros", "current_sha": "b2" * 20}  # what a checkout recorded in this data before
MARKER = "ouroboros/remote_capability.json"
SKILL = "---\nname: {name}\ndescription: A test skill.\nversion: {version}\ntype: instruction\n---\nBody.\n"


def runs_from(monkeypatch, folder):
    """The program's code lies in ``folder``: that, and no file or variable, tells what runs."""
    monkeypatch.setattr(launch_roots, "__file__", str(folder / "ouroboros" / "launch_roots.py"))


def installed_from(site_packages, record):
    """The metadata an installer writes beside the body, with ``direct_url.json`` when it knows a source."""
    metadata = site_packages / "ouroboros-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: ouroboros\nVersion: 1.0\n", encoding="utf-8")
    if record is not None:
        (metadata / "direct_url.json").write_text(json.dumps(record), encoding="utf-8")
    return metadata / "direct_url.json"


def link(path, target):
    """A file link. Windows may reserve those for a privilege, and then only the cases that need one are skipped."""
    try:
        path.symlink_to(target)
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("creating file symlinks needs an additional privilege on this Windows runner")


def link_into_cache(body, cache):
    """``uv --link-mode symlink``: real folders, and each file a link into the installer's cache."""
    for path in [path for path in body.rglob("*") if path.is_file()]:
        stored = cache / path.relative_to(body)
        stored.parent.mkdir(parents=True, exist_ok=True)
        path.rename(stored)
        link(path, stored)


def settings_client(package, monkeypatch, document):
    """``(client, path)``: Settings over this data, a save's own follow-up included."""
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config, route_choice
    from ouroboros.gateway import settings

    saved = package.data / "settings.json"
    saved.write_text(json.dumps(document), encoding="utf-8")
    for owner, name, value in ((config, "DATA_DIR", package.data), (config, "SETTINGS_PATH", saved), (route_choice, "_VIEW", None)):
        monkeypatch.setattr(owner, name, value)
    for key in document:
        monkeypatch.delenv(key, raising=False)
    app = settings_app(monkeypatch, saved, side_effects=True)
    app.routes.append(Route("/api/settings", settings.api_settings_get, methods=["GET"]))
    return TestClient(app), saved


def administered(monkeypatch, tmp_path):
    """An administrator's policy covers this installation from here on."""
    policy = tmp_path / "admin" / "deployment-policy.json"
    policy.parent.mkdir()
    policy.write_text(json.dumps({"version": 1}), encoding="utf-8")
    monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    deployment_policy.reset_for_tests()


@pytest.fixture
def package(tmp_path, monkeypatch):
    """``SimpleNamespace(body, project, data, tree, start)``: this process runs from ``body`` in the environment the
    server's first lines export. A Git process of the body's folder fails the test; ``start`` is the unguarded Popen."""
    project = tmp_path / "project"
    body = project / ".venv" / "lib" / "site-packages" / PACKAGE_FOLDER
    for rel in (*PACKAGED_ESSENTIALS, "skills/shipped/SKILL.md", "ouroboros/cli.py", "ouroboros/launch_roots.py"):
        (body / rel).parent.mkdir(parents=True, exist_ok=True)
        (body / rel).write_text(f"# shipped {rel}\n", encoding="utf-8")
    (body / "skills" / "builtin.json").write_text(json.dumps({"skills": [{"name": "shipped"}]}), encoding="utf-8")
    (body / "skills" / "shipped" / "SKILL.md").write_text(SKILL.format(name="shipped", version="1.0.0"), encoding="utf-8")
    (body / MARKER).write_text(json.dumps({"reads": ["remote_main"]}), encoding="utf-8")
    (project / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    git(project, "init", "-q", "-b", "somebody")
    git(project, "add", ".gitignore")
    git(project, "commit", "-qm", "their project")
    data = isolate(monkeypatch, tmp_path)
    runs_from(monkeypatch, body)
    for key, value in launch_roots.direct_entry_environment(body).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("ouroboros.config.REPO_DIR", body)
    for name, value in (("REPO_DIR", body), ("DRIVE_ROOT", data)):
        monkeypatch.setattr(git_ops, name, value, raising=False)
    monkeypatch.delenv(deployment_policy.POLICY_ENV, raising=False)
    deployment_policy.reset_for_tests()
    start = subprocess.Popen.__init__

    def guarded(self, args, *rest, **kwargs):
        words = [os.fsdecode(word) for word in args] if isinstance(args, (list, tuple)) else [str(args)]
        if pathlib.Path(words[0]).name in {"git", "git.exe"}:
            folder = pathlib.Path(kwargs.get("cwd") or os.getcwd())
            for at, word in enumerate(words[:-1]):
                folder = folder / words[at + 1] if word == "-C" else folder
            if folder.resolve().is_relative_to(body.resolve()):
                pytest.fail(f"Git started in the installed program: {words}")
        return start(self, args, *rest, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)

    def tree():
        head = git(project, "for-each-ref"), git(project, "status", "--porcelain", "--ignored")
        return head, sorted(str(p.relative_to(body)) for p in body.rglob("*") if "__pycache__" not in p.parts)

    yield SimpleNamespace(body=body, project=project, data=data, tree=tree, start=start)
    deployment_policy.reset_for_tests()


def test_the_executing_code_says_what_runs_and_binds_the_entry(package, tmp_path, monkeypatch):
    """No file in a folder, no missing ``.git`` and no inherited variable makes a package or unmakes one."""
    source = tmp_path / "unpacked-source"  # an archive has no .git either
    source.mkdir()
    for theirs in (source, package.project):
        (theirs / "PACKAGED.md").write_text("a name any project may use\n", encoding="utf-8")
        assert not launch_roots.packaged_body(theirs)
    assert launch_roots.packaged_body() and launch_roots.packaged_body(package.body / "ouroboros")
    stale = {"OUROBOROS_REPO_DIR": str(source)}
    assert launch_roots.direct_entry_environment(package.body, stale)["OUROBOROS_REPO_DIR"] == str(package.body)
    assert launch_roots.configured_roots(stale).repo_dir == package.body.resolve(), "its commands serve it as well"
    assert "GIT_CEILING_DIRECTORIES" not in launch_roots.direct_entry_environment(package.body, {}), "children keep theirs"
    (package.body / "BIBLE.md").unlink()
    assert launch_roots.packaged_body(package.body), "a damaged package is still its installer's"

    runs_from(monkeypatch, source)
    assert not launch_roots.packaged_body() and not launch_roots.packaged_body(package.body)
    assert "OUROBOROS_REPO_DIR" not in launch_roots.direct_entry_environment(source, stale), "an explicit root still wins"
    shell = {"OUROBOROS_REPO_DIR": str(package.body), "OUROBOROS_APP_ROOT": str(tmp_path), "OUROBOROS_DATA_DIR": "data"}
    assert launch_roots.direct_entry_environment(source, shell)["OUROBOROS_REPO_DIR"] == str(source)
    assert launch_roots.configured_roots(shell).repo_dir == tmp_path / "repo", "nor does the app take the library over"


def test_a_checkout_may_have_the_bodys_name_and_a_lost_package_stays_one(tmp_path, monkeypatch):
    """A source holds its build recipes and a wheel's body never does. A loss adds none: a package without its files, or
    without its folder, is no checkout for a shell that still names it."""
    checkout, emptied, gone = (tmp_path / place / PACKAGE_FOLDER for place in ("theirs", "library", "removed"))
    (checkout / "packaging").mkdir(parents=True)
    emptied.mkdir(parents=True)
    for program in (checkout, tmp_path / "another"):  # their own server, then a command or the app started elsewhere
        runs_from(monkeypatch, program)
        assert not launch_roots.packaged_body() and not launch_roots.packaged_body(checkout)
        assert launch_roots.package_git_answer(["git", "status"], checkout) == "", "its Git stays its own"
        for named, served in ((checkout, checkout), (emptied, tmp_path / "repo"), (gone, tmp_path / "repo")):
            shell = {"OUROBOROS_REPO_DIR": str(named), "OUROBOROS_APP_ROOT": str(tmp_path), "OUROBOROS_DATA_DIR": "data"}
            assert launch_roots.configured_roots(shell).repo_dir == served
            assert launch_roots.direct_entry_environment(program, shell) == (
                {} if named == checkout else {"OUROBOROS_REPO_DIR": str(program)})


def test_a_package_whose_files_link_into_the_installers_cache_is_itself(package, tmp_path, monkeypatch):
    """``uv --link-mode symlink``: a script started by its path runs from the cache, the console commands from here.
    Either way the installation is the folder of links, with the installer's record beside it, and what it serves is
    the folder of real files, where every path check resolves."""
    from starlette.staticfiles import StaticFiles

    cache = tmp_path / "cache" / "archive-v0" / "digest" / PACKAGE_FOLDER
    link_into_cache(package.body, cache)
    recorded = installed_from(package.body.parent, {"vcs_info": {"commit_id": COMMIT}})
    installed_from(cache.parent, {"vcs_info": {"commit_id": "c3" * 20}})  # the cache's is no record of this installation
    for folder in (package.body, cache):
        runs_from(monkeypatch, folder)
        assert launch_roots.packaged_body(package.body) and launch_roots.packaged_body(cache / "ouroboros")
        assert not launch_roots.packaged_body(package.project)
        with monkeypatch.context() as interpreter:
            interpreter.setattr(sys, "path", [*sys.path, str(package.body)])  # the entry its path file makes
            assert os.path.samefile(launch_roots.own_folder(), package.body)
            assert {launch_roots.packaged_commit(place) for place in (package.body, cache, cache / "ouroboros")} == {COMMIT}
            recorded.rename(recorded.with_suffix(".away"))
            assert launch_roots.packaged_commit(cache) == "", "unknown, never the cache's"
            recorded.with_suffix(".away").rename(recorded)
        served = launch_roots.direct_entry_environment(package.body, {})["OUROBOROS_REPO_DIR"]
        assert os.path.samefile(served, cache) and os.path.samefile(launch_roots.configured_roots({}).repo_dir, cache)
        assert launch_roots.foreign_checkout(served, package.data) == "", "the server and its settings name one folder"
        assert StaticFiles(directory=pathlib.Path(served, "web")).lookup_path("index.html")[1], "a link out of it is a 404"
    linked, source = tmp_path / "linked-checkout", tmp_path / "checkout"
    for checkout in (linked, source):
        (checkout / "ouroboros").mkdir(parents=True)
    (source / "ouroboros" / "launch_roots.py").touch()
    link(linked / "ouroboros" / "launch_roots.py", source / "ouroboros" / "launch_roots.py")
    runs_from(monkeypatch, linked)
    assert os.path.samefile(launch_roots.own_folder(), source), "a checkout is still where its files lie"


def test_a_script_started_through_its_link_finds_its_own_installation(tmp_path):
    """Where Python makes a linked script's real folder its first import root, a Restart and ``--start`` run the cache's
    code; elsewhere they run it through the links. Either way the installation is the folder of links."""
    repo = pathlib.Path(launch_roots.__file__).resolve().parents[1]
    site, cache = tmp_path / "site-packages", tmp_path / "cache" / PACKAGE_FOLDER
    body = site / PACKAGE_FOLDER
    (body / "ouroboros").mkdir(parents=True)
    for rel in ("ouroboros/launch_roots.py", "ouroboros/installation_stop.py"):
        shutil.copyfile(repo / rel, body / rel)
    (body / "ouroboros" / "__init__.py").write_text("", encoding="utf-8")
    (body / "server.py").write_text(
        "import json, site, sys\n"
        "site.addsitedir(sys.argv[1])\n"  # an environment's own interpreter reads the path file before the script
        "from ouroboros import launch_roots as own\n"
        "print(json.dumps([__file__, own.__file__, str(own.own_folder()), own.packaged_commit(own.own_folder())]))\n",
        encoding="utf-8")
    link_into_cache(body, cache)
    shutil.copyfile(repo / "packaging" / "wheel" / "ouroboros.pth", site / "ouroboros.pth")
    installed_from(site, {"vcs_info": {"commit_id": COMMIT}})
    script = str(body / "server.py")
    ran = subprocess.run([sys.executable, "-B", script, str(site)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    started, loaded, found, commit = json.loads(ran.stdout)
    assert os.path.samefile(started, script) and os.path.samefile(loaded, cache / "ouroboros" / "launch_roots.py")
    assert os.path.samefile(found, body) and commit == COMMIT
    if os.name == "posix":
        assert os.path.samefile(os.path.dirname(loaded), cache / "ouroboros"), "the hard case: imported from the cache"


@pytest.mark.parametrize("damage,named", [
    (lambda body: (body / "prompts" / "SYSTEM.md").unlink(), "prompts/SYSTEM.md"),
    (lambda body: shutil.rmtree(body / "skills" / "shipped"), "skills/shipped/SKILL.md"),
    (lambda body: (body / "skills" / "builtin.json").write_text("{}", encoding="utf-8"), "skills/builtin.json"),
    (lambda body: (body / "skills" / "builtin.json").unlink(), "skills/builtin.json"),
    (lambda body: (body / "server.py").unlink(), "server.py"),
], ids=["prompt", "built-in skill", "damaged index", "no index", "server"])
def test_an_incomplete_package_says_so_before_anything_is_written(package, command, capsys, damage, named):
    """A missing built-in would read as one a release removed, and its installed copy would be uninstalled."""
    assert launch_roots.packaged_body_gaps(package.body) == ()
    damage(package.body)
    assert launch_roots.packaged_body_gaps(package.body) == (named,)
    with pytest.raises(SystemExit) as stopped:  # the entry's first step, before a project import or a write
        launch_roots.enter_direct(package.body)
    said = capsys.readouterr().err
    assert stopped.value.code == 2 and named in said
    assert "uv tool upgrade --reinstall ouroboros" in said, "a bare `uv tool install ouroboros` names the package index"
    with pytest.raises(command.cli.CLIError, match=named):  # `--start` discards the server's own words
        command.cli._start_local_server("http://127.0.0.1:9876")


@pytest.mark.parametrize("record,commit", [
    ({"url": "https://example.invalid/o.git", "vcs_info": {"vcs": "git", "commit_id": COMMIT}}, COMMIT),
    ({"url": "file:///wheels/o.whl", "archive_info": {}}, ""), ({"vcs_info": {"commit_id": "main"}}, ""),
    ({"vcs_info": None}, ""), (None, "")])
def test_its_commit_is_the_installers_record_or_unknown(package, record, commit):
    """Never the enclosing project's HEAD and never the pair an earlier checkout left in the same data."""
    from ouroboros import store_switch
    from ouroboros.gateway import state
    from ouroboros.utils import get_git_info

    installed_from(package.body.parent, record)
    assert launch_roots.packaged_commit(package.body) == commit
    assert get_git_info(package.body) == ("", commit)
    assert state._runtime_repo_identity(dict(EARLIER)) == (None, commit)
    assert store_switch.rev_parse(package.body, "HEAD") == commit and store_switch.rev_parse(package.body, "main") == ""


def test_a_checkout_that_names_no_commit_still_serves_its_recorded_pair(tmp_path, monkeypatch):
    from ouroboros.gateway import state

    monkeypatch.setattr("ouroboros.config.REPO_DIR", tmp_path)
    assert state._runtime_repo_identity(dict(EARLIER)) == (EARLIER["current_branch"], EARLIER["current_sha"])


def test_every_door_to_the_program_refuses_in_the_installers_words_before_git(package):
    from ouroboros import body_candidate
    from ouroboros.gateway import control
    from supervisor import evolution_lifecycle, git_ops_updates, update_recovery

    before = package.tree()
    words = deployment_policy.PACKAGED_REFUSAL
    assert "uv tool upgrade ouroboros" in words and "source checkout" in words and "organization" not in words
    assert deployment_policy.body_owner() == "packaged_installation"
    assert control._body_refusal() == {"error": words, "code": "packaged_installation"}
    assert git_ops.checkout_and_reset("ouroboros") == (False, words)
    assert git_ops_updates.boot_checkout_refusal(package.body) == deployment_policy.PACKAGED_STATUS
    assert deployment_policy.PACKAGED_STATUS in git_ops.ensure_repo_present(), "the archive bootstrap creates no repository"
    assert git_ops.sync_runtime_dependencies(reason="bootstrap") == (True, "packaged_installation")
    status = git_ops.compute_managed_update_status(fetch=True)
    assert (status["managed"], status["check_ok"], status["warnings"]) == (False, None, [])
    assert update_recovery.recovery_git_log()[0] == 409
    with pytest.raises(body_candidate.CandidateRefused) as refused:
        body_candidate._serving_worktree(package.body)
    assert (refused.value.code, refused.value.text) == ("PACKAGED_INSTALLATION", words)
    assert "source checkout" in evolution_lifecycle.evolution_block_reason()
    assert evolution_lifecycle.evolution_block_notice()["notice"]["code"] == "evolution_packaged_body"
    assert deployment_policy.newer_version_step() == "upgrade_ouroboros_package"
    assert package.tree() == before


@pytest.mark.parametrize("left_behind", [False, True], ids=["project around", "repository in site-packages"])
def test_ouroboros_starts_no_git_in_the_library_and_reads_no_repository_there(package, monkeypatch, left_behind):
    """Dozens of readers ask Git about the serving folder. Each gets Git's own answer outside a repository without a
    start: the project around the library is its owner's, and so is a ``.git`` an earlier release made beside it."""
    from ouroboros import (
        evolution_checkpoints, mutation_attribution, review, review_body_fact, review_overrides, skill_catalogue,
        workspace_admission,
    )
    from ouroboros.tools import health, shell_effects
    from supervisor import worker_pool_lifecycle, workers

    site = package.body.parent
    if left_behind:
        git(site, "init", "-q", "-b", "ouroboros")
        git(site, "add", "-f", ".")
        git(site, "commit", "-qm", "a first start of an earlier release")
    before = package.tree()
    head, answer = ["git", "rev-parse", "HEAD"], "fatal: not a git repository"
    for folder in (package.body, package.body / "ouroboros"):
        said = work_domain.run(head, cwd=folder, capture_output=True, text=True)
        assert (said.returncode, said.stdout) == (128, "") and said.stderr.startswith(answer)
    raw = work_domain.run(head, cwd=str(package.body), stdout=subprocess.PIPE, input=b"x")
    assert (raw.returncode, raw.stdout, raw.stderr) == (128, b"", None), "the caller's streams, as subprocess.run gives them"
    with pytest.raises(subprocess.CalledProcessError):
        work_domain.run(head, cwd=package.body, check=True)
    assert git_ops.git_capture(head)[0] == 128, "the runner that fetches, resets and cleans"
    assert git_ops._run_git_process_bounded(head, timeout=5, text=False)[:2] == (128, b"")
    assert shell_effects._get_changed_files(package.body) is None, "no Git listing, not a clean tree"
    assert evolution_checkpoints._git_value(package.body, ["rev-parse", "HEAD"]) == ""
    surface = {"surface_type": "system_repo", "root": str(package.body)}
    assert "git" not in mutation_attribution._capture_surface(surface, deadline=time.monotonic() + 5)
    assert not workspace_admission.has_git_metadata(package.body)
    assert review_body_fact.repository_root(package.body / "BIBLE.md") is None
    assert skill_catalogue._serving_identities(package.body, {"BIBLE.md": b"x"}) == {}
    assert "BIBLE.md" in review.candidate_repo_paths(package.body), "the project ignores .venv, the program's files are read"
    monkeypatch.setattr(review_overrides, "_landed_rows", lambda _data: {COMMIT: {}})
    assert review_overrides.landed_line(package.body, package.data, base="main", target=COMMIT, running=True) == ""
    monkeypatch.setattr(workers, "REPO_DIR", package.body, raising=False)
    relation = worker_pool_lifecycle._worker_sha_relation(COMMIT, "c3" * 20)
    assert relation["relation"] == "unavailable" and relation["relation_error"].startswith(answer)
    report = health._codebase_health(make_ctx(package.body, package.data, "root-health"))
    assert "an installed package has no Git history" in report and "Text growth" not in report
    assert package.tree() == before

    here = work_domain.run(["git", "rev-parse", "--show-toplevel"], cwd=package.project, capture_output=True, text=True)
    assert os.path.samefile(here.stdout.strip(), package.project), "the project itself is as open as ever"
    assert workspace_admission.has_git_metadata(package.project)
    assert os.path.samefile(review_body_fact.repository_root(package.project / "their.py"), package.project)


def test_a_tasks_own_command_in_the_library_finds_no_repository(package, monkeypatch, tmp_path):
    """The agent's command does start Git: there, and only there, it looks no further than the library."""
    from ouroboros.tools.shell_process import _shell_env_for_cwd

    ctx, fence, kept = make_ctx(package.body, package.data, "root-shell"), "GIT_CEILING_DIRECTORIES", str(tmp_path / "kept")
    monkeypatch.setenv(fence, kept)
    monkeypatch.setattr(subprocess.Popen, "__init__", package.start)
    git(package.body.parent, "init", "-q")  # what an earlier release's first start left
    found = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=package.body, capture_output=True,
                           env=_shell_env_for_cwd(ctx, package.body))
    assert (found.returncode, found.stdout) == (128, b"")
    library, *theirs = _shell_env_for_cwd(ctx, package.body / "ouroboros")[fence].split(os.pathsep)
    assert os.path.samefile(library, package.body.parent) and theirs == [kept]
    assert _shell_env_for_cwd(ctx, package.project)[fence] == kept, "their own folders keep their own rule"


def test_a_git_hook_cannot_choose_the_installed_servers_repository(package, tmp_path, monkeypatch):
    """The review diff came from the task, but the reads beside it still saw the hook's repository."""
    from ouroboros import commit_admission, preflight_receipts, reference_books, review

    mine, theirs = package.data / "task_drives" / "main", package.project / ".git"
    mine.mkdir(parents=True)
    (mine / ".gitignore").write_bytes(b"# mine\n")
    for words in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A"], ["commit", "-qm", "mine"]):
        git(mine, *words)
    head = git(mine, "rev-parse", "HEAD").strip()
    (mine / "new.txt").write_bytes(b"mine\n")
    kept = {"GIT_CEILING_DIRECTORIES": str(tmp_path / "kept"), "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.quotePath", "GIT_CONFIG_VALUE_0": "false"}
    named = {"GIT_DIR": str(theirs), "GIT_WORK_TREE": str(package.project), "GIT_INDEX_FILE": str(theirs / "index"),
             "GIT_OBJECT_DIRECTORY": str(theirs / "objects")}
    for name, value in {**kept, **named}.items():
        monkeypatch.setenv(name, value)
    with monkeypatch.context() as source:
        runs_from(source, package.project)
        launch_roots.enter_direct(package.project)
        assert all(os.environ.get(k) == v for k, v in named.items())  # a checkout's own boot sees and checks them

    launch_roots.enter_direct(package.body)
    assert all(os.environ.get(k) == v for k, v in kept.items())
    assert review._blob_texts(mine, ["HEAD:.gitignore", ":.gitignore"]) == {"HEAD:.gitignore": "# mine\n", ":.gitignore": "# mine\n"}
    assert reference_books._git_bytes(mine, "rev-parse", "HEAD").decode().strip() == head
    assert commit_admission.changed_worktree_paths(mine, strict=True) == ["new.txt"]
    assert preflight_receipts._of_repository({"tested": {"head": head}}, str(mine))


def test_package_restart_checks_its_own_quiz_reader_despite_a_checkout_switch(package, monkeypatch):
    from ouroboros import server_control, store_switch
    from supervisor import update_quiz_turn as quiz

    intent = package.data / store_switch.INTENT_REL
    intent.parent.mkdir(exist_ok=True)
    intent.write_bytes(b"{}")
    reader = package.body / "supervisor/update_quiz_turn.py"
    reader.parent.mkdir(exist_ok=True)
    reader.write_bytes(f'QUIZ_READER = "{quiz.QUIZ_READER}"'.encode("ascii"))
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: False)
    assert quiz.checkout_reads_quiz_interval(package.data, package.body)
    reader.write_bytes(b"old")
    assert not quiz.checkout_reads_quiz_interval(package.data, package.body)
    assert intent.read_bytes() == b"{}"


@pytest.mark.parametrize("packaged", [True, False], ids=["package", "checkout"])
def test_a_token_is_saved_and_a_checkouts_code_copy_stays_its_own(package, monkeypatch, tmp_path, packaged):
    """The token serves every other GitHub operation, so it is saved. The copy's credential and the choice to keep the
    code here are written in a checkout's Git: a package has none to write, to warn about or to fail on."""
    copy, token = "me/earlier-copy", "fictional-new"
    checkout = make_serving(tmp_path)
    git(checkout, "remote", "add", "origin", f"https://github.com/{copy}.git")
    if not packaged:
        runs_from(monkeypatch, checkout)
        monkeypatch.setattr(git_ops, "REPO_DIR", checkout)
    before = package.tree()
    client, saved = settings_client(package, monkeypatch, {"GITHUB_REPO": copy, "GITHUB_TOKEN": "fictional-old"})
    with client:
        rotated = client.post("/api/settings", json={"GITHUB_TOKEN": token})
        kept = json.loads(saved.read_text(encoding="utf-8"))
        cleared = [client.post("/api/settings", json=body) for body in ({"GITHUB_REPO": ""}, {"unset": ["GITHUB_REPO"]})]
    assert rotated.status_code == 200 and "GitHub code copy" not in rotated.text, rotated.text
    assert kept == {"GITHUB_REPO": copy, "GITHUB_TOKEN": token}
    credential = checkout / ".git" / "ouroboros-code-copy.credentials"
    assert (credential.is_file() and token in credential.read_text(encoding="utf-8")) is not packaged
    assert [answer.status_code for answer in cleared] == ([403, 403] if packaged else [200, 200]), cleared[0].text
    if packaged:
        refusal = {"error": deployment_policy.PACKAGED_REFUSAL, "saved": False, "code": "packaged_installation"}
        assert [answer.json() for answer in cleared] == [refusal, refusal]
        assert json.loads(saved.read_text(encoding="utf-8")) == kept, "the checkout still finds its copy named"
    assert package.tree() == before


def _resume_turn(monkeypatch, data, *, allowed=True):
    """Run the real startup decision and record the turn instead of starting a model."""
    from supervisor import worker_chat_lane as lane

    pool = SimpleNamespace(DRIVE_ROOT=data, load_state=lambda: {"owner_chat_id": 7}, PENDING=[], chat_turn_liveness=lambda: False)
    calls = []
    monkeypatch.setattr(lane, "_pool", lambda: pool)
    monkeypatch.setattr(lane, "conversation_turn_live", lambda: False)
    monkeypatch.setattr(lane, "owner_conversation_gate_open", lambda: allowed)
    monkeypatch.setattr(lane, "handle_chat_direct", lambda chat, text, *_: calls.append((chat, text)) or {"task": {"id": "r"}})
    lane.auto_resume_after_restart()
    log = data / "logs/supervisor.jsonl"
    if log.exists():
        assert "auto_resume_error" not in log.read_text(encoding="utf-8")
    assert len(calls) <= 1 and all(chat == 7 and text.startswith("[auto-resume after restart]") for chat, text in calls)
    return bool(calls)


def _interrupted_cycle_ends(package):
    from ouroboros.utils import append_jsonl
    from supervisor.events import _handle_evolution_task_done

    campaign = json.loads((package.data / "state/evolution_campaign.json").read_text(encoding="utf-8"))
    _handle_evolution_task_done(
        SimpleNamespace(DRIVE_ROOT=package.data, REPO_DIR=package.body, append_jsonl=append_jsonl), evt={}, task_id="t1",
        task={"id": "t1", "metadata": {"evolution_transaction": campaign.get("active_transaction")}},
        task_done_event={"status": "cancelled"}, outcome_axes={"execution": {"status": "cancelled"}}, cost=0, rounds=0)


def test_evolution_a_checkout_left_in_this_data_waits_for_it(package, monkeypatch, tmp_path):
    """The choice after a task is a paid request, so a package, whose code nobody here may change, asks none. The count
    of tasks, the next request, the campaign and its switch stay as the checkout left them, and it goes on with them."""
    from ouroboros import post_task_evolution
    from supervisor import message_bus, queue, state

    checkout, asked, said = make_serving(tmp_path), [], []
    for key, value in (("OUROBOROS_POST_TASK_EVOLUTION", "true"), ("OUROBOROS_POST_TASK_EVOLUTION_CADENCE", "every_n:1"),
                       ("OUROBOROS_RUNTIME_MODE", "pro"), ("TOTAL_BUDGET", "0")):
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(post_task_evolution, "_decide_promotion",
                        lambda *_a: asked.append("paid") or {"promote": True, "objective": "Say less"})
    for sender in (queue, message_bus):
        monkeypatch.setattr(sender, "send_with_budget", lambda *args, **_kw: said.append(args))
    state.init(package.data)
    state.save_state({"owner_chat_id": 1, "evolution_mode_enabled": False, "evolution_owner_stopped": False})
    queue.init(package.data)
    queue.init_queue_refs([], {}, {"value": 0})

    def serves(folder):
        runs_from(monkeypatch, folder)
        monkeypatch.setattr(git_ops, "REPO_DIR", folder)

    def a_task_ends():
        chosen = post_task_evolution.maybe_promote(SimpleNamespace(drive_root=package.data), {"type": "task", "id": "t1"}, None)
        return bool(chosen), post_task_evolution.apply_pending_request(package.data)

    def files():
        return {path.name: path.read_bytes() for path in (package.data / "state").glob("*evolution*")}

    serves(checkout)
    assert a_task_ends() == (True, True) and a_task_ends() == (True, False), "a campaign is on: the next request waits"
    campaign = package.data / "state/evolution_campaign.json"
    prior = json.loads(campaign.read_text(encoding="utf-8"))
    prior["pending_owner_report"] = {"transaction_id": "tx0", "task_id": "t0", "cycle_outcome": "absorbed"}
    campaign.write_text(json.dumps(prior), encoding="utf-8")
    left, switch = files(), state.load_state()
    assert len(asked) == 2 and len(left) == 3 and switch["evolution_mode_enabled"] is True

    serves(package.body)
    assert a_task_ends() == (False, False)
    for access in ("light", "pro"):
        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", access)
        queue.enqueue_evolution_task_if_needed()
    shown = queue.get_evolution_status_snapshot()
    assert (shown["enabled"], shown["status"]) == (False, "packaged_installation") and "source checkout" in shown["detail"]
    assert (len(asked), queue.PENDING, said, files(), state.load_state()) == (2, [], [], left, switch)

    serves(checkout)
    queue.enqueue_evolution_task_if_needed()
    assert [task["type"] for task in queue.PENDING] == ["evolution"]
    assert len(said) == 1 and "pending_owner_report" not in json.loads(campaign.read_text(encoding="utf-8"))


@pytest.mark.parametrize("marked", [False, True], ids=["found at the start", "asked by its restart"])
def test_a_cycle_a_checkout_left_before_its_restart_is_absorbed_at_its_own_next_start(package, monkeypatch, tmp_path, marked):
    """The installed commit can even match the checkout's. Only that checkout can verify its adoption."""
    from ouroboros import agent_startup_checks, process_custody
    from supervisor import evolution_lifecycle, queue, state

    checkout = make_serving(tmp_path)
    commit = git(checkout, "rev-parse", "HEAD")
    state.init(package.data)
    state.save_state({"owner_chat_id": 1, "evolution_mode_enabled": True, "evolution_owner_stopped": False})
    queue.init(package.data)
    campaign = package.data / "state" / "evolution_campaign.json"
    marker = campaign.with_name("pending_restart_verify.json")
    campaign.write_text(json.dumps({"id": "c1", "status": "active", "active_transaction": {
        "campaign_id": "c1", "transaction_id": "tx1", "task_id": "t1", "commit_sha": commit,
        "restart_required": True, "restart_verified": False}}),
        encoding="utf-8")
    if marked:
        marker.write_text(json.dumps({"expected_sha": commit}), encoding="utf-8")

    def starts(folder, running):
        monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: f"{folder.name}-{running}")
        env = SimpleNamespace(drive_path=lambda rel: package.data / rel, repo_dir=folder, drive_root=package.data)
        woken = _resume_turn(monkeypatch, package.data)
        agent_startup_checks.verify_restart(env, running)
        return woken

    def snapshot():
        return campaign.read_bytes(), marker.read_bytes() if marker.exists() else None, state.load_state()

    before = snapshot()
    for running in ("", COMMIT, commit):
        assert not starts(package.body, running)
        assert snapshot() == before
    _interrupted_cycle_ends(package)
    assert snapshot() == before
    evolution_lifecycle.note_package_restart(package.data, "package only")
    note = package.data / evolution_lifecycle.PACKAGE_RESTART_FILE
    saved = note.read_bytes()
    runs_from(monkeypatch, checkout)
    assert starts(checkout, commit) is marked
    done = json.loads(campaign.read_text(encoding="utf-8"))
    assert "active_transaction" not in done and done["transaction_history"][-1]["cycle_outcome"] == "absorbed"
    assert not marker.exists() and note.read_bytes() == saved


def test_a_package_still_finishes_an_owner_stop(package):
    from supervisor import evolution_lifecycle, queue, state

    state.init(package.data)
    state.save_state({"owner_chat_id": 1})
    queue.init(package.data)
    queue.init_queue_refs([], {}, {"value": 0})
    assert evolution_lifecycle.start_evolution_campaign("Improve", source="test")["status"] == "active"
    state.update_state(lambda live: live.update(evolution_owner_stopped=True))
    _interrupted_cycle_ends(package)
    assert evolution_lifecycle._read_evolution_campaign()["status"] == "stopped"


@pytest.mark.parametrize("performed", [False, True])
def test_only_a_performed_package_restart_wakes_main_once(package, runtime, monkeypatch, performed):  # noqa: F811
    from ouroboros.tools import control_runtime

    # Even a stale checkout marker cannot authorize a wake here, or be overwritten by the tool.
    marker = runtime.root / "state/pending_restart_verify.json"
    marker.write_text('{"expected_sha":"old"}', encoding="utf-8")
    before = marker.read_bytes()
    monkeypatch.setattr(control_runtime, "run_cmd", lambda *_a, **_kw: pytest.fail("asked Git about a package"))
    runtime.ctx.repo_dir = runtime.host.REPO_DIR = package.body
    ready = {**accept(runtime), "phase": "ready"}
    assert not _resume_turn(monkeypatch, runtime.root)
    exits = []
    server = runtime.server
    monkeypatch.setattr(server, "_safe_restart_serialized", lambda *_a, **_kw: (performed, "test"))
    monkeypatch.setattr(server, "_begin_task_teardown", lambda **_kw: ("cancelled", "restart"))
    monkeypatch.setattr(server, "_managed_update_pending_kwargs", lambda: {})
    monkeypatch.setattr(server, "_request_restart_exit", lambda: exits.append(True))
    runtime.host.safe_restart = lambda **_kw: (True, "")
    runtime.host.update_state = lambda change: change({})
    runtime.host.kill_workers = lambda **_kw: None
    runtime.workers.RUNNING.pop("requester")
    server._handle_restart_in_supervisor(ready, runtime.host)
    server._check_pending_restart_drain(runtime.host)
    assert exits == ([True] if performed else [])
    assert [_resume_turn(monkeypatch, runtime.root) for _ in range(2)] == [performed, False]
    assert marker.read_bytes() == before


def test_a_held_package_start_cannot_wake_main_later(package, monkeypatch):
    from supervisor.evolution_lifecycle import note_package_restart

    note_package_restart(package.data, "asked")
    assert not _resume_turn(monkeypatch, package.data, allowed=False)
    assert not _resume_turn(monkeypatch, package.data)


def test_the_version_history_a_checkout_saved_is_shown_and_none_is_built(package):
    from ouroboros import evolution_history

    row = {"tag": "v7.0.0", "version": "7.0.0", "date": "2026-10-01T00:00:00+00:00", "commit": COMMIT}
    (package.data / evolution_history.SNAPSHOT_REL).write_text(json.dumps({
        "schema": evolution_history.SCHEMA, "refs": "r", "versions": [row], "commits": {}, "blob_lines": {}}), encoding="utf-8")
    shown = evolution_history.EvolutionHistory().projection(str(package.body), str(package.data), force=True)
    assert [version["tag"] for version in shown["versions"]] == ["v7.0.0"]
    assert (shown["refresh"]["state"], shown["refresh"]["error"]) == ("idle", ""), "no failure to show or to retry"


def test_an_evolution_task_a_checkout_left_queued_ends_in_the_packages_words(package, monkeypatch):
    from ouroboros.task_results import load_task_result
    from supervisor import queue, state, workers

    monkeypatch.setenv("TOTAL_BUDGET", "100")
    state.init(package.data)
    state.save_state({**state.load_state(), "spent_usd": 0.0, "owner_chat_id": 1})
    said, waiting = [], [{"id": "evo1", "type": "evolution", "text": "x", "admitted_dispatch": "none"}]
    for owner in (workers, queue):
        monkeypatch.setattr(owner, "DRIVE_ROOT", package.data)
        monkeypatch.setattr(owner, "PENDING", waiting)
    for name in ("WORKERS", "RUNNING"):
        monkeypatch.setattr(workers, name, {})
    monkeypatch.setattr(workers, "send_with_budget", lambda _chat, text, **_kw: said.append(text))
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)
    workers.assign_tasks()
    row = load_task_result(package.data, "evo1")
    assert waiting == [] and row["status"] == "cancelled" and "source checkout" in row["result"]
    assert "cancel_policy_reason" not in row["outcome_axes"]["execution"], "no light mode refused it"
    assert len(said) == 1 and "source checkout" in said[0]


def test_a_boot_leaves_before_git_remotes_and_packages(package, monkeypatch):
    import server

    asked = []

    class Supervisor:
        def __getattr__(self, name):
            return lambda *_args, **_kwargs: asked.append(name) or (True, "OK")

    monkeypatch.setattr(server, "REPO_DIR", package.body)
    saved = {"GITHUB_REPO": "me/earlier-copy", "GITHUB_TOKEN": "token"}
    assert server._bootstrap_supervisor_repo(saved, Supervisor()) == (True, "OK")
    assert asked == ["init", "safe_restart"]


def test_start_and_restart_smoke_the_same_folder_and_drop_a_checkouts_pair(package, monkeypatch):
    facts, smokes = [], []
    monkeypatch.setattr(git_ops_reset, "_record_checkout_facts", lambda pair, **_kw: facts.append(pair))
    monkeypatch.setattr(git_ops, "import_test", lambda: smokes.append(True) or {"ok": len(smokes) == 1, "returncode": 1})
    assert git_ops.safe_restart(reason="bootstrap") == (True, "OK: the installed package, unchanged")
    assert facts == [{"current_branch": None, "current_sha": None}]
    ok, said = git_ops.safe_restart(reason="owner")
    assert not ok and "no other version or package was tried" in said and deployment_policy.PACKAGED_STATUS in said
    assert (git_ops_reset._bootstrap_snapshot(), git_ops_reset._clean_dev_head()) == (None, "")


def test_a_merge_in_the_enclosing_checkout_does_not_hold_package_restart(package, monkeypatch):
    from ouroboros import server_restart
    from supervisor import update_merge

    marker = package.project / ".git" / update_merge.UPDATE_TX_MARKER_NAME
    tx = {"phase": "assisted_resolution"}
    marker.write_text(json.dumps(tx), encoding="utf-8")
    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda **_kw: object())
    monkeypatch.setattr(update_merge, "release_update_lock", lambda _lock: None)
    monkeypatch.setattr(server_restart, "restart_preflight", lambda *_args: "")
    assert update_merge.read_update_tx_strict() == ("absent", {})
    assert server_restart._safe_restart_serialized(lambda **_kw: (True, "ready"), reason="owner_restart",
                                                   unsynced_policy="rescue_and_reset") == (True, "ready")
    assert not (package.body / ".git").exists()
    monkeypatch.setattr(git_ops, "REPO_DIR", package.project)
    assert update_merge.read_update_tx_strict() == ("valid", tx)


def test_a_spawned_successor_keeps_the_folder_the_server_was_started_in(package, monkeypatch, tmp_path):
    """Windows, and a failed exec, start the next generation themselves; a library is no place to run in."""
    from ouroboros import process_custody, server_control

    spawned = []
    monkeypatch.setattr(server_control, "IS_WINDOWS", False)
    monkeypatch.setattr(server_control.os, "execvpe", lambda *_a: (_ for _ in ()).throw(OSError("no exec")))
    monkeypatch.setattr(process_custody, "spawn_supervised",
                        lambda argv, **kwargs: spawned.append(kwargs["cwd"]) or SimpleNamespace(pid=1))
    for root in (package.body, tmp_path):
        server_control.restart_current_process("127.0.0.1", 9123, repo_dir=root, log=logging.getLogger("test"))
    assert spawned == [None, str(tmp_path)]


def test_the_updates_panel_names_the_installer_and_an_administrator_first(package, monkeypatch, tmp_path):
    from ouroboros.gateway.control import _managed_update_payload

    payload = _managed_update_payload(fetch=False, include_tags=True)
    assert payload["packaged_installation"] == deployment_policy.PACKAGED_STATUS and "managed_by_deployment" not in payload
    assert (payload["current_sha"], payload["available"], payload["managed"], payload["update_channel"]) == ("", False, False, "")
    administered(monkeypatch, tmp_path)
    assert deployment_policy.body_owner() == "managed_by_deployment"
    assert "packaged_installation" not in _managed_update_payload(fetch=False, include_tags=False)
    for folder in (package.body, tmp_path / "source"):
        runs_from(monkeypatch, folder)
        client, _saved = settings_client(package, monkeypatch, {"TOTAL_BUDGET": 25})
        with client:
            policy = client.get("/api/settings").json()["_meta"]["policy_state"]
        assert "deployment" in policy
        assert policy.get("packaged_installation") == (deployment_policy.BODY_STATUS if folder == package.body else None)


@pytest.mark.parametrize("managed", [False, True], ids=["package installer", "administrator"])
def test_status_describes_this_program_and_not_the_checkout_that_shares_its_data(package, monkeypatch, tmp_path, managed):
    """``/status`` read the branch, commit and Evolution switch a checkout had saved. A package names its own version, with
    the commit its installer recorded, and says that Evolution cannot run here and why."""
    from ouroboros.version import get_version
    from supervisor import state
    from supervisor.evolution_lifecycle import PACKAGED_BLOCK

    if managed:
        administered(monkeypatch, tmp_path)
    state.init(package.data)
    state.save_state({**EARLIER, "evolution_mode_enabled": True, "evolution_cycle": 3, "owner_chat_id": 1})

    def shown():
        return [line for line in state.status_text({}, [], {}).splitlines() if line.startswith(("version:", "evolution:"))]

    refused = f"evolution: enabled=0, cycle=3 ({PACKAGED_BLOCK})"
    assert shown() == [f"version: {get_version()}", refused]
    installed_from(package.body.parent, {"vcs_info": {"commit_id": COMMIT}})
    assert shown() == [f"version: {get_version()}@{COMMIT[:8]}", refused]
    runs_from(monkeypatch, tmp_path / "source")
    assert shown() == ["version: ouroboros@b2b2b2b2", "evolution: enabled=1, cycle=3"], "the checkout's own stay saved"
    state.update_state(lambda live: state.mark_unconfirmed(live, "evolution_mode_enabled"))
    assert shown()[1] == "evolution: enabled=unknown, cycle=3", "a switch a recovery could not confirm is neither"


@pytest.mark.parametrize("packaged", [True, False], ids=["package", "checkout"])
def test_a_reviews_next_step_is_one_this_installation_can_take(package, tmp_path, packaged, monkeypatch):
    """A package commits nothing, so its ``review_status`` offers no commit. What a checkout recorded in this data stays
    whole, with the reference that checkout goes on from."""
    from tests.test_review_status_waves import _row, _status

    (package.data / "locks").mkdir(exist_ok=True)
    source = tmp_path / "source"
    source.mkdir()
    if not packaged:
        runs_from(monkeypatch, source)
    ctx = make_ctx(package.body if packaged else source, package.data, "author-task")
    for recorded, offered in ((False, "commit_reviewed"), (True, "to commit the current bytes")):
        if recorded:
            _row(package.data, "commit_reviewed")
        status = _status(ctx)
        assert (offered not in status["next_step"]) is packaged, status["next_step"]
        assert ("source checkout" in status["next_step"]) is packaged, status["next_step"]
        assert [row["tool_name"] for row in status["attempts"]] == ["commit_reviewed"] * recorded
        assert (status.get("review_reference") or {}).get("surface") == ("commit" if recorded else None)


@pytest.mark.parametrize("packaged", [True, False], ids=["package", "checkout"])
def test_a_package_offers_and_saves_no_update_channel(package, monkeypatch, tmp_path, packaged):
    """``uv tool upgrade`` follows the reference the package was installed from: a channel would only promise. The one
    a checkout saved in this data stays for it, and every other save goes on."""
    if not packaged:
        runs_from(monkeypatch, tmp_path / "source")
    client, saved = settings_client(package, monkeypatch, {"OUROBOROS_UPDATE_CHANNEL": "qa"})
    with client:
        shown = client.get("/api/settings").json()["_meta"]
        other = client.post("/api/settings", json={"OUROBOROS_UPDATE_CHANNEL": "development", "TOTAL_BUDGET": 25})
        kept = json.loads(saved.read_text(encoding="utf-8"))
        default = client.post("/api/settings", json={"unset": ["OUROBOROS_UPDATE_CHANNEL"], "if_unchanged": {
            "OUROBOROS_UPDATE_CHANNEL": client.get("/api/settings").json()["_meta"]["tokens"]["OUROBOROS_UPDATE_CHANNEL"]}})
        rest = client.post("/api/settings", json={"TOTAL_BUDGET": 30})
    assert shown["policy_state"].get("packaged_installation") == (deployment_policy.PACKAGED_STATUS if packaged else None)
    assert [answer.status_code for answer in (other, default, rest)] == ([403, 403, 200] if packaged else [200] * 3), other.text
    after = json.loads(saved.read_text(encoding="utf-8"))
    assert after["TOTAL_BUDGET"] == 30 and after.get("OUROBOROS_UPDATE_CHANNEL") == ("qa" if packaged else None)
    if packaged:
        assert kept == {"OUROBOROS_UPDATE_CHANNEL": "qa"}, "a refused save writes nothing"
        assert (other.json()["code"], other.json()["saved"]) == ("packaged_installation", False)
        assert "install it again" in other.json()["error"]


def test_its_own_agent_reads_how_it_is_updated_and_no_offer_a_checkout_saved(package):
    from ouroboros import update_letter

    offer = {"managed_update_cache": {"available": True, "checked_head_sha": COMMIT, "latest_sha": "c3" * 20}}
    for head in ("", COMMIT):
        fact = update_letter.official_update_projection(head, drive_root=package.data, state=offer)
        assert (fact["status"], fact["how"]) == ("packaged_installation", deployment_policy.PACKAGED_STATUS)
        assert fact["running"]["sha"] == head and set(fact) == {"status", "how", "running"}


def test_optional_packages_stay_installable_unless_an_organization_provides_them(package, monkeypatch):
    """They join the interpreter and replace nothing of the program: only a deployment's policy closes these doors."""
    from ouroboros.local_model_launch import runtime_install_offer

    assert deployment_policy.interpreter_refusal() == "" and runtime_install_offer() == "offered"
    monkeypatch.setattr(deployment_policy, "current", lambda: object())
    assert deployment_policy.interpreter_refusal() == deployment_policy.BODY_REFUSAL and runtime_install_offer() == "managed"


def test_an_ordinary_restart_reads_the_remote_bindings_shipped_in_the_package(package):
    from ouroboros import remote_engines

    assert remote_engines.next_generation_kinds() == ("package", frozenset({"remote_main"}))
    (package.body / MARKER).unlink()
    assert remote_engines.next_generation_kinds() == ("package", None), "an unread marker guarantees nothing"


def test_work_without_a_folder_runs_in_its_scratch_and_not_in_the_library(package, tmp_path):
    from ouroboros.dialogue_provenance import presence_metadata_binding
    from ouroboros.tool_access import folderless_scratch_dir
    from ouroboros.tools.tool_resolution import active_repo_dir_for

    place = {"presence": {"binding_id": "place-1"}}
    assert presence_metadata_binding(place) == "place-1"
    checkout = make_serving(tmp_path)
    for metadata in ({}, {"resource_intent": {"kind": "system_repo"}}, place):
        ctx = make_ctx(package.body, package.data, "root-1", task_metadata=dict(metadata))
        scratch = package.data.resolve() / "task_drives" / "root-1"
        assert folderless_scratch_dir(ctx, create=False) == scratch == active_repo_dir_for(ctx), metadata
        assert folderless_scratch_dir(make_ctx(checkout, package.data, "root-1", task_metadata=dict(metadata)),
                                      create=False) is None, "a checkout's Main still works in the checkout"
    room = make_ctx(package.body, package.data, "root-2", task_metadata={"_project_room_dir": str(package.project)})
    assert folderless_scratch_dir(room, create=False) is None, "a room keeps its own folder"


def test_the_project_around_the_library_is_not_ouroboros(package):
    from ouroboros.code_intelligence import _enumerate_files, _git_head
    from ouroboros.review_body_fact import BODY_TRUE, body_fact
    from ouroboros.workspace_copies import source_is_system_repo

    assert not source_is_system_repo(package.project, package.body)
    assert not source_is_system_repo(package.project, package.body, require_known=True)
    assert source_is_system_repo(package.body / "ouroboros", package.body)
    assert body_fact(package.project, system_repo=package.body, manifest={}, data_dir=package.data).body != BODY_TRUE
    files, _nested, _limits = _enumerate_files(package.body)
    assert package.body / "BIBLE.md" in files, "the project ignores .venv, the program's own files are read"
    assert _git_head(package.body) == ""


def test_tools_leave_the_program_alone_and_say_where_to_work(package, monkeypatch):
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    before = package.tree()
    registry = ToolRegistry(repo_dir=package.body, drive_root=package.data)
    ctx = make_ctx(package.body, package.data, "root-tools")
    registry.set_context(ctx)
    for name, args in (("write_file", {"root": "system_repo", "path": "ouroboros/cli.py", "content": "x"}),
                       ("prepare_self_change", {}), ("prepare_self_change", {"in_place": True})):
        said = registry.execute(name, args)
        assert "PACKAGED_INSTALLATION" in said and "source checkout" in said, (name, args, said)
    history = registry.execute("vcs_read", {"action": "status", "root": "system_repo"})
    assert "no Git history" in history and "somebody" not in history, history
    written = registry.execute("write_file", {"path": "note.txt", "content": "made here"})
    assert (package.data / "task_drives" / "root-tools" / "note.txt").read_text(encoding="utf-8") == "made here", written
    assert package.tree() == before


def test_an_administrators_package_offers_no_body_candidate(package, monkeypatch, tmp_path):
    """A candidate is a copy of a checkout: a library has none, whoever replaces it."""
    from ouroboros.tools.registry import ToolRegistry

    administered(monkeypatch, tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    registry, before = ToolRegistry(repo_dir=package.body, drive_root=package.data), package.tree()
    registry.set_context(make_ctx(package.body, package.data, "root-managed"))
    refused = registry.execute_result("commit_reviewed", {"commit_message": "Say less"})
    assert refused.code == "MANAGED_BY_DEPLOYMENT" and deployment_policy.BODY_REFUSAL in refused.text, refused
    assert "in a separate source checkout" in refused.text and "body candidate" not in refused.text, refused
    assert package.tree() == before


def test_built_in_skills_follow_an_upgrade_and_keep_a_persons_edits(package, monkeypatch):
    """No Git names the bundled tree of a package, so every start compares contents instead of trusting a receipt:
    an upgrade reaches the untouched copy, an edited one waits for its owner, and the package's own is only read."""
    from ouroboros import skill_builtin

    def bundle(name, version):
        (seeds / name).mkdir(exist_ok=True)
        (seeds / name / "SKILL.md").write_text(SKILL.format(name=name, version=version), encoding="utf-8")

    def ensure():
        return skill_builtin.ensure_builtin_skills(package.data, repo_dir=package.body, log_obj=logging.getLogger("test"),
                                                   dependency_pass=False)

    monkeypatch.setenv("OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS", "true")
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", package.data / "settings.json")
    (package.data / "skills").mkdir()
    seeds, installed = package.body / "skills", package.data / "skills" / "native"
    for name in ("edited", "untouched"):
        bundle(name, "1.0.0")
        assert skill_builtin.install_builtin_skill(name, drive_root=package.data, seed_dir=seeds)["ok"]
    mine = installed / "edited" / "SKILL.md"
    mine.write_text(mine.read_text(encoding="utf-8") + "My own line.\n", encoding="utf-8")
    kept = mine.read_bytes()
    earlier = package.data / "state" / "native_seed.json"  # a checkout that used this data before left its receipt
    earlier.write_text(json.dumps({"schema_version": 6, "repo": "/a/checkout", "seed_tree": COMMIT}), encoding="utf-8")
    assert ensure() == 0 and mine.read_bytes() == kept
    for name in ("edited", "untouched"):
        bundle(name, "1.1.0")  # what ``uv tool upgrade`` brings
    shipped = {path: path.read_bytes() for path in seeds.rglob("*") if path.is_file()}
    assert ensure() == 1
    assert skill_builtin._version(installed / "untouched") == "1.1.0" and mine.read_bytes() == kept
    assert ensure() == 0 and not earlier.exists(), "the next start changes nothing and trusts no receipt"
    assert {path: path.read_bytes() for path in seeds.rglob("*") if path.is_file()} == shipped


@pytest.fixture(params=["copied", "linked", "linked, run from the cache"])
def command(request, package, monkeypatch, tmp_path):
    """The installed console commands, called from a folder with its own ``server`` and ``ouroboros``. ``elsewhere``
    holds the folders of a ``server.py`` that is not the command's: that caller's and the installer's cache."""
    from ouroboros import cli

    caller, cache = tmp_path / "another-checkout", tmp_path / "cache" / PACKAGE_FOLDER
    (caller / "ouroboros").mkdir(parents=True)
    (caller / "server.py").write_text("raise SystemExit('foreign')\n", encoding="utf-8")
    monkeypatch.chdir(caller)
    monkeypatch.setattr(sys, "path", [str(caller), *sys.path, str(package.body)])
    monkeypatch.delitem(sys.modules, "server", raising=False)
    monkeypatch.delenv("OUROBOROS_SERVER_REEXEC_ARGV_JSON", raising=False)
    (package.body / "server.py").write_text(
        "import json, os, sys\n"
        "from ouroboros.server_entrypoint import _cli_reset\n"
        "def executable_main():\n"
        "    replay = _cli_reset.get()\n"
        "    return {'argv': list(sys.argv), 'restart': json.loads(os.environ['OUROBOROS_SERVER_REEXEC_ARGV_JSON']),\n"
        "            'reset': list(replay.reset) if replay else None}\n", encoding="utf-8")
    if request.param != "copied":
        link_into_cache(package.body, cache)
    if request.param.endswith("cache"):
        runs_from(monkeypatch, cache)
    yield SimpleNamespace(cli=cli, script=str(package.body / "server.py"), elsewhere=(caller, cache))
    sys.modules.pop("server", None)


@pytest.mark.parametrize("imported", ["nothing", "another program's", "the cache's copy", "a folder's"])
def test_both_commands_load_their_sibling_server_and_replay_it_by_path(command, monkeypatch, imported):
    """``python -m ouroboros.cli`` after a Restart would load the checkout the person stands in. A ``server`` this
    process imported from elsewhere answers for neither command: that checkout's, the installer's cache copy of this
    very file, or a folder of that name, which has no file."""
    files = dict(zip(("another program's", "the cache's copy"), command.elsewhere))

    def call(entry, *argv):
        if imported != "nothing":
            other = SimpleNamespace(executable_main=lambda: pytest.fail(f"ran {imported}"))
            other.__file__ = str(files[imported] / "server.py") if imported in files else None
            monkeypatch.setitem(sys.modules, "server", other)
        monkeypatch.setattr(sys, "argv", list(argv))
        ran = entry()
        assert sys.modules["server"].__file__ == command.script and launch_roots.own_server() is sys.modules["server"]
        return ran

    ran = call(lambda: command.cli._server_command(SimpleNamespace(host="127.0.0.1", port=9000)),
               "/bin/ouroboros", "server", "--port", "9000")
    recipe = [command.script, "--host=127.0.0.1", "--port=9000"]
    assert ran == {"argv": ["/bin/ouroboros"], "restart": recipe, "reset": recipe}
    ran = call(launch_roots.web_main, "/bin/ouroboros-web", "--port", "9001")
    assert ran["argv"] == ran["restart"] == [command.script, "--port", "9001"]


def test_the_entry_script_wins_over_a_package_of_the_same_name(command):
    folder = pathlib.Path(command.script).parent / "server"
    folder.mkdir()
    (folder / "__init__.py").write_text("raise AssertionError('not the entry script')\n", encoding="utf-8")
    assert launch_roots.own_server().__file__ == command.script


def test_a_command_without_its_own_server_file_runs_no_other(package, command, tmp_path, monkeypatch, capsys):
    """The caller's ``server.py`` and the installer's cache copy still exist, and one of them is imported already."""
    (package.body / "server.py").unlink()
    monkeypatch.setattr(sys, "argv", ["/bin/ouroboros", "server"])
    for folder in command.elsewhere:
        monkeypatch.setitem(sys.modules, "server", SimpleNamespace(
            __file__=str(folder / "server.py"), executable_main=lambda: pytest.fail("ran another server")))
        for entry in (lambda: command.cli._server_command(SimpleNamespace(host="", port=0)), launch_roots.web_main):
            with pytest.raises(SystemExit) as stopped:
                entry()
            assert stopped.value.code == 2 and f"lacks server.py in {package.body}." in capsys.readouterr().err
    runs_from(monkeypatch, tmp_path / "checkout")
    with pytest.raises(ModuleNotFoundError, match="checkout"):  # nor does a damaged checkout run the caller's
        launch_roots.own_server()


def test_a_started_server_runs_its_script_outside_the_library(command, monkeypatch):
    calls = []
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(command.cli.subprocess, "Popen", lambda argv, **kw: calls.append((argv, kw)))
    command.cli._start_local_server("http://127.0.0.1:9876")
    (argv, kwargs), = calls
    assert argv == [sys.executable, command.script, "--host", "127.0.0.1", "--port", "9876"]
    assert kwargs["cwd"] == pathlib.Path.home() and "PYTHONPATH" not in kwargs["env"]


def test_the_local_model_server_is_this_installations_and_works_where_it_was_called(tmp_path, monkeypatch):
    """``python -m`` looks first in the folder a command was called from, and Python 3.10 cannot leave it out: another
    checkout there would serve the model. The folder stays the server's own for a relative model path and the runtime."""
    from ouroboros import local_model

    monkeypatch.chdir(tmp_path)
    for name, text in {
        "ouroboros/__init__.py": "raise SystemExit('foreign')\n", "model.gguf": "",
        "llama_cpp/__init__.py": "", "llama_cpp/server/__init__.py": "",
        "llama_cpp/server/__main__.py": (  # the vendor's server, which the owned one imports, says what started it
            "import json, os, sys, ouroboros\n"
            "print(json.dumps([ouroboros.__file__, sys.argv, os.path.isfile(sys.argv[2])]), file=sys.stderr)\n"
            "raise SystemExit(0)\n"),
    }.items():
        pathlib.Path(name).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(name).write_text(text, encoding="utf-8")
    started, manager = [], local_model.LocalModelManager()
    monkeypatch.setattr(manager, "_watch", started.append)
    monkeypatch.setattr("ouroboros.process_custody.record_process", lambda *_a, **_kw: None)
    manager.start_server("model.gguf", port=8123, n_gpu_layers=0, n_ctx=8192, runtime_checked=True)
    manager._stderr_thread.join(timeout=60)
    said = manager._stderr_buf.decode()
    assert started[0].wait(timeout=60) == 0, said
    loaded, (script, *argv), model_found = json.loads(said.splitlines()[-1])
    own = pathlib.Path(local_model.__file__).parent
    assert os.path.samefile(loaded, own / "__init__.py") and os.path.samefile(script, own / "local_model_server.py")
    assert argv == ["--model", "model.gguf", "--port", "8123", "--n_gpu_layers", "0", "--n_ctx", "8192"] and model_found
