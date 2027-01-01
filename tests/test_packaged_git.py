"""A uv Git install whose data lies inside somebody's own project too (#6067): Git there never answers for that project.

A task without a folder of its own works in one inside the data. Every way it reaches Git, to read or to change, finds
no repository above the data, while one it makes there or is given is found as ever. A Restart starts the same installed
files again: the commit uv recorded is compared with no checkout, and an earlier checkout's data stays whole. A review
of the installed files, on this computer or on another engine, reads them as they are and leaves nothing among them.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import time
from types import SimpleNamespace

import pytest

from ouroboros import (
    deployment_policy, launch_roots, server_restart, store_bindings, store_switch, work_domain, workspace_admission)
from ouroboros.launch_roots import PACKAGE_FOLDER
from ouroboros.tools import github
from supervisor import git_ops
from tests._review_session_route_shared import FakeLLM, _terminal_detail
from tests._review_session_route_shared import fake_route as __fake_route
from tests.body_candidate_support import git, isolate, make_ctx

pytest_plugins = ("tests._remote_engine_stand",)
fake_route = __fake_route

COMMIT = "a1" * 20
NO_REPOSITORY = "not a git repository"
PLACE = {"presence": {"binding_id": "place-1"}}
STOPPED = {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": {"state": "completed", "unconfirmed": []}}
ITSELF = {"GIT_DIR": ".git", "GIT_WORK_TREE": ".", "GIT_INDEX_FILE": ".git/index"}  # the folder a test's own Git runs in


def runs_from(monkeypatch, folder):
    """The program's code lies in ``folder``: that, and no file or variable, tells what runs."""
    monkeypatch.setattr(launch_roots, "__file__", str(folder / "ouroboros" / "launch_roots.py"))


def ways(*names):
    """The package installed or started in each of these ways, as its fixture tells."""
    return pytest.mark.parametrize("package", names, indirect=True)


@pytest.fixture
def package(tmp_path, monkeypatch, request):
    """``SimpleNamespace(body, project, data, theirs, started)``: this process runs from ``body``, which uv installed from
    ``COMMIT`` inside ``project``, a clean clone one commit behind its origin that ignores the library and the data in it.
    ``theirs()`` is what Git keeps of the project and ``started`` the Git commands this process ran. Two ways lie past
    every ceiling: ``separator``, a project whose path holds the separator of Git's list of them, and ``named``, a start
    from a shell that names the project's repository to Git, as a hook's does."""
    way = getattr(request, "param", "plain")
    origin, project = tmp_path / "origin", tmp_path / (f"pro{os.pathsep}ject" if way == "separator" else "project")
    origin.mkdir()
    git(origin, "init", "-q", "-b", "somebody")
    for step, behind in (("one", True), ("two", True), ("newer", False)):
        (origin / f"{step}.py").write_text(f"# {step}\n", encoding="utf-8")
        git(origin, "add", "-A")
        git(origin, "commit", "-qm", f"their {step}")
        if step == "two":
            git(tmp_path, "clone", "-q", str(origin), str(project))
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid")):
        git(project, "config", key, value)  # so a revert there would succeed
    (project / ".git" / "info" / "exclude").write_text(".venv/\ndata/\n", encoding="utf-8")
    body = project / ".venv" / "lib" / "site-packages" / PACKAGE_FOLDER
    record = body.parent / "ouroboros-7.0.0.dist-info"
    for path, text in ((body / "ouroboros" / "launch_roots.py", "# shipped\n"),
                       (record / "METADATA", "Metadata-Version: 2.1\nName: ouroboros\nVersion: 7.0.0\n"),
                       (record / "direct_url.json", json.dumps({
                           "url": "https://example.invalid/ouroboros", "vcs_info": {"vcs": "git", "commit_id": COMMIT}}))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    data = isolate(monkeypatch, project)
    runs_from(monkeypatch, body)
    for key, value in (("OUROBOROS_REPO_DIR", str(body)), ("OUROBOROS_RUNTIME_MODE", "cyber_pro")):
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("ouroboros.config.REPO_DIR", body)
    for module in ("ouroboros.config", "ouroboros.server_restart"):
        monkeypatch.setattr(f"{module}.DATA_DIR", data)
    for name, value in (("REPO_DIR", body), ("DRIVE_ROOT", data)):
        monkeypatch.setattr(git_ops, name, value, raising=False)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *args, **kwargs: (True, ""))
    monkeypatch.delenv(deployment_policy.POLICY_ENV, raising=False)
    deployment_policy.reset_for_tests()
    if way == "named":
        for name, place in (("GIT_DIR", ".git"), ("GIT_WORK_TREE", "."), ("GIT_INDEX_FILE", ".git/index")):
            monkeypatch.setenv(name, str(project / place))

    def theirs():
        return [git(project, *words) for words in (["for-each-ref"], ["status", "--porcelain", "--branch"], ["ls-files", "-s"])]

    started, start = [], subprocess.Popen.__init__

    def recorded(self, args, *rest, **kwargs):
        words = [os.fsdecode(word) for word in args] if isinstance(args, (list, tuple)) else [str(args)]
        if pathlib.Path(words[0]).name in {"git", "git.exe"}:
            started.append(words)
        return start(self, args, *rest, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", recorded)
    yield SimpleNamespace(body=body, project=project, data=data, theirs=theirs, started=started)
    deployment_policy.reset_for_tests()


def tools(package, task_id, **metadata):
    """The tools of a direct chat on the package, called as its own calls are."""
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=package.body, drive_root=package.data)
    registry.set_context(make_ctx(package.body, package.data, task_id, is_direct_chat=True, task_metadata={
        "root_task_id": task_id, "work_kind": "owner", **metadata}))
    return registry


@pytest.mark.parametrize("name,args", [
    ("vcs_read", {"action": "status"}),
    ("vcs_read", {"action": "diff"}),
    ("vcs_read", {"action": "log"}),
    ("vcs_pull_ff", {}),
    ("vcs_revert", {"sha": "HEAD", "confirm": True}),
    ("vcs_restore", {"confirm": True}),
    ("run_command", {"cmd": ["git", "log", "-1"]}),
], ids=lambda value: value.get("action", "") if isinstance(value, dict) else value)
def test_a_task_without_a_folder_reaches_no_repository_above_its_own(package, name, args):
    """Main's work and a place's. The project's history was read here, its branch moved, one of its commits undone, and
    where it does not ignore the data a restore removed the task's own files."""
    if name == "vcs_restore":
        (package.project / ".git" / "info" / "exclude").write_text(".venv/\n", encoding="utf-8")
    for task_id, metadata in (("main", {}), ("place", PLACE)):
        registry = tools(package, task_id, **metadata)
        registry.execute("write_file", {"path": "note.txt", "content": "the task's own\n"})
        note = package.data / "task_drives" / task_id / "note.txt"
        before = package.theirs()
        said = registry.execute(name, args)
        assert NO_REPOSITORY in said.lower() and "their two" not in said, said
        assert note.read_text(encoding="utf-8") == "the task's own\n"
        assert package.theirs() == before


def test_a_service_of_such_a_task_reaches_none_either(package):
    registry = tools(package, "main")
    registry.execute("start_service", {"name": "probe", "cmd": ["git", "log", "-1"]})
    deadline, said = time.monotonic() + 30, ""
    while NO_REPOSITORY not in said and "their two" not in said and time.monotonic() < deadline:
        time.sleep(0.05)
        said = registry.execute("service_logs", {"name": "probe"})
    registry.execute("stop_service", {"name": "probe"})
    assert NO_REPOSITORY in said and "their two" not in said, said


@ways("plain", "separator", "named")
def test_a_repository_the_task_makes_or_is_given_is_found_as_ever(package):
    """The limit is on what lies above the data: nothing inside it, and no folder named to the task, is hidden."""
    registry, scratch = tools(package, "main"), package.data / "task_drives" / "main"
    top = ["git", "rev-parse", "--show-toplevel"]
    registry.execute("run_command", {"cmd": ["git", "init", "-q"]})
    (scratch / "deep").mkdir()
    (scratch / "deep" / "mine.txt").write_text("mine\n", encoding="utf-8")
    assert "deep/" in registry.execute("vcs_read", {"action": "status"})
    selected = scratch / "selected"
    git(package.project, "worktree", "add", "-q", "--detach", str(selected))
    for folder, found in ((scratch / "deep", scratch), (selected, selected), (package.project, package.project)):
        said = registry.execute("run_command", {"cmd": top, "cwd": str(folder)})
        assert f"\n{found.resolve().as_posix()}\n" in f"\n{said}\n", (folder, said)
    room = tools(package, "room", _project_room_dir=str(package.project))
    assert "their two" in room.execute("vcs_read", {"action": "log"})
    assert "their two" in room.execute("run_command", {"cmd": ["git", "log", "-1"]})


@ways("separator", "named")
def test_a_way_past_every_ceiling_leads_to_none_either(package):
    """A revert undid a commit of the project here."""
    registry, before = tools(package, "main"), package.theirs()
    for name, args in (("vcs_read", {"action": "log"}), ("vcs_revert", {"sha": "HEAD", "confirm": True}),
                       ("run_command", {"cmd": ["git", "log", "-1"]})):
        said = registry.execute(name, args)
        assert NO_REPOSITORY in said.lower() and "their two" not in said, (name, said)
    assert package.theirs() == before


@ways("separator", "named")
def test_an_index_a_caller_names_for_its_own_command_stays(package, tmp_path):
    """A snapshot is taken through one, so that the staged files of the repository it reads stay as they are."""
    from ouroboros.tools import patch_staging

    scratch, patch, before = package.data / "task_drives" / "main", tmp_path / "new.patch", package.theirs()
    scratch.mkdir(parents=True)
    (scratch / "mine.txt").write_text("mine\n", encoding="utf-8")
    patch.write_bytes(b"diff --git a/new.txt b/new.txt\nnew file mode 100644\n"
                      b"--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+new\n")
    work_domain.run(["git", "init", "-q"], cwd=scratch, env={**os.environ}, check=True)
    add = ["git", "add", "-A"]
    for held, run in (("mine.txt", lambda env: work_domain.run(add, cwd=scratch, env=env, check=True)),
                      ("mine.txt", lambda env: git_ops._run_git_process_bounded(add, timeout=60, cwd=scratch, env=env)),
                      ("new.txt", lambda env: patch_staging.git_apply(scratch, patch, ["--cached"], env=env))):
        index = {"GIT_INDEX_FILE": str(tmp_path / "index")}
        run({**os.environ, **index})
        assert git(scratch, "ls-files", env={**ITSELF, **index}) == held
        (tmp_path / "index").unlink()
    assert (scratch / ".git").is_dir() and not (scratch / ".git" / "index").exists()
    assert package.theirs() == before


@ways("named")
def test_a_task_pulls_what_its_own_clone_lacks(package, tmp_path):
    """The fetch went into the project: its branches of origin moved, and the clone was called up to date."""
    registry, origin = tools(package, "main"), tmp_path / "origin"
    registry.execute("run_command", {"cmd": ["git", "clone", "-q", str(origin), "."]})
    (origin / "later.py").write_text("# later\n", encoding="utf-8")
    for words in (["add", "-A"], ["commit", "-qm", "their later"]):
        git(origin, *words, env=ITSELF)
    before = package.theirs()
    said = registry.execute("vcs_pull_ff", {})
    assert "Pulled origin/somebody" in said and "their later" in said, said
    assert (package.data / "task_drives" / "main" / "later.py").is_file() and package.theirs() == before


@ways("named")
@pytest.mark.parametrize("three_way", [False, True], ids=["plain", "three-way"])
def test_a_helpers_patch_lands_in_the_repository_it_was_made_for(package, tmp_path, monkeypatch, three_way):
    """A task keeps a repository in its own folder and its helper's patch comes back there. Git took the project for the
    repository and that folder for a part of it, so it passed over every file and still answered 0."""
    from ouroboros.tools import patch_staging

    mine, patch = package.data / "task_drives" / "main" / "mine", tmp_path / "workspace.patch"
    mine.mkdir(parents=True)
    for name in ("one.py", "gone.py"):
        (mine / name).write_bytes(f"# my {name}\n".encode())
    for words in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A"], ["commit", "-qm", "mine"]):
        git(mine, *words, env=ITSELF)
    (mine / "one.py").write_bytes(b"# from the helper\n")
    (mine / "gone.py").unlink()
    git(mine, "diff", "--binary", f"--output={patch}", env=ITSELF)
    git(mine, "checkout", "-q", "--", ".", env=ITSELF)
    before, names = package.theirs(), ["gone.py", "one.py"]

    def state():
        return ({path.name: path.read_text(encoding="utf-8") for path in mine.glob("*.py")},
                git(mine, "ls-files", "-s", env=ITSELF))

    def land():
        return patch_staging.apply_and_stage(mine, patch, None, names, patch_staging.index_entries(mine, names), [],
                                             three_way=three_way)

    own = state()
    with monkeypatch.context() as late:  # staging fails, so the applied patch is taken back
        late.setattr(patch_staging, "stage_applied", lambda *args, **kwargs: ("no staging", []))
        undone = land()
    assert undone["reverted"] is True and "rollback_problem" not in undone and state() == own, undone
    done = land()
    assert not done["staging_failure"] and done["transfer_complete"], done
    files, index = state()
    assert files == {"one.py": "# from the helper\n"} and "gone.py" not in index and index != own[1]
    assert git(mine, "diff", "--name-only", env=ITSELF) == "" and package.theirs() == before


@ways("plain", "separator", "named")
def test_a_tasks_own_folder_is_sent_to_another_engine_as_it_is(package, tmp_path, monkeypatch):
    """The project, which ignores the data, was asked what the folder holds: nothing of it was sent."""
    from tests.test_remote_readonly_folder import _stage, _work_members

    scratch, before = package.data / "task_drives" / "main", package.theirs()
    scratch.mkdir(parents=True)
    for name in ("mine.txt", "mine.log"):
        (scratch / name).write_text("mine\n", encoding="utf-8")
    assert _work_members(_stage(tmp_path, monkeypatch, scratch, "readonly")[1]) == ["mine.log", "mine.txt"]
    git(scratch, "init", "-q", env=ITSELF)  # now a repository of the task's own answers for it
    (scratch / ".gitignore").write_text("*.log\n", encoding="utf-8")
    assert _work_members(_stage(tmp_path, monkeypatch, scratch, "readonly")[1]) == [".gitignore", "mine.txt"]
    assert package.theirs() == before


REPORT = "Read: BIBLE.md in full.\n\n# Deep self-review\n\nNothing to change.\n"
SEND_LIMIT = 40_000  # characters one send may hold: the constitution below is longer


def reviewed_as_installed(package, monkeypatch, target, engine=""):
    """``/review`` of the installed files by a reader on ``engine``: the exact text it was to read, longer than one send
    may be. The files stay as uv laid them, and no Git was asked about them."""
    from ouroboros import deep_self_review, review_execution
    from ouroboros.reviewer_slot_config import ConfiguredReviewerSlot
    from ouroboros.tools import review_helpers

    (package.body / "docs").mkdir()
    (package.body / "docs" / "DEVELOPMENT.md").write_text("# Dev\n\n## Rules\n\nx\n", encoding="utf-8")
    (package.body / "BIBLE.md").write_text("# BIBLE\n\n" + "What holds here \U0001f600\n" * 5_000, encoding="utf-8")
    monkeypatch.setattr(review_helpers, "REPO_ROOT", package.body)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    start, seats = review_execution.run_delegated_review_session, []
    monkeypatch.setattr(review_execution, "run_delegated_review_session", lambda **seat: seats.append(seat) or start(**seat))
    row = ConfiguredReviewerSlot(slot_id="deep-reader", kind="agent_session", target_id=target, session_target=target,
                                 engine=engine)
    before, held = package.theirs(), installed_files(package)
    package.started.clear()
    said, _usage = deep_self_review.run_deep_self_review(
        package.body, package.data, FakeLLM(), lambda _said: None, task_id="t-deep", slot=row)
    started = list(package.started)
    assert said.endswith(REPORT), said
    assert installed_files(package) == held and package.theirs() == before
    assert not started, started
    [seat] = seats
    assert seat["invocation"].surface == "deep_self_review" and seat["root"] == str(package.body)
    return seat["prompt"].encode("utf-8")


def installed_files(package):
    return {path.relative_to(package.body).as_posix(): path.read_bytes() if path.is_file() else None
            for path in package.body.rglob("*")}


def test_a_long_review_of_the_installed_files_is_read_from_the_tasks_store(package, monkeypatch, fake_route):
    """Its text was written into ``.review-drive`` among them."""
    from ouroboros import claudexor_daemon

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", fake_route)
    monkeypatch.setattr(fake_route, "ask_input_limits", lambda _self, *, capabilities=None: {"fake-review": {"prompt_budget": SEND_LIMIT}},
                        raising=False)
    fake_route.detail = _terminal_detail(REPORT)
    text = reviewed_as_installed(package, monkeypatch, "fake-review=fake-small")
    [sent] = [body for gateway in fake_route.instances for body in gateway.start_requests]
    assert len(sent["prompt"]) + len(sent["instructions"]) <= SEND_LIMIT < len(text.decode("utf-8"))
    page = pathlib.Path(re.search(r"Read the file `([^`]+)` with your file tools", sent["prompt"]).group(1))
    assert page.read_bytes() == text and page.is_relative_to(package.data)
    assert sent["scope"]["root"] == str(package.body)


def test_a_long_review_on_another_engine_brings_the_installed_files_and_its_text(package, monkeypatch, host):
    """Git was started among them, and the project it found ignores the library: none of them arrived, only the text,
    which had been written there too."""
    from ouroboros import remote_engines, subagents

    monkeypatch.setattr(subagents, "route_health", lambda *_args, **_kwargs: ("", ""))  # the stand keeps no inventory
    monkeypatch.setattr(remote_engines.RemoteEngineGateway, "ask_input_limits",
                        lambda _self, *, capabilities=None: {"codex": {"prompt_budget": SEND_LIMIT}})
    host.state.update(run_state="succeeded", primary_output={"text": REPORT, "truncated": False}, start_bytes=[])
    text = reviewed_as_installed(package, monkeypatch, "codex=gpt-6", engine="vps")
    [sent] = [json.loads(body) for body in host.state["start_bytes"]]
    assert len(sent["prompt"]) + len(sent["instructions"]) <= SEND_LIMIT < len(text.decode("utf-8"))
    named = re.search(r"Read the file mapped from `([^`]+)` in HOST PATH MAP with your file tools", sent["prompt"]).group(1)
    page = pathlib.Path(re.search(re.escape(named) + r" -> ([^;]+?)(?:;|\.$)", sent["instructions"]).group(1))
    assert page.read_bytes() == text and page.is_relative_to(host.remote_root)
    work = pathlib.Path(sent["scope"]["root"])
    arrived = {path.relative_to(work).as_posix(): path.read_bytes() for path in work.rglob("*")
               if path.is_file() and ".git" not in path.relative_to(work).parts}
    assert arrived == {name: data for name, data in installed_files(package).items() if data is not None}


@ways("separator")
def test_from_outside_a_repository_git_then_reads_one_folder_and_searches_none(package):
    """What a limit costs that Git's list cannot spell: a folder deep in a repository has to be the one a command starts
    in, or the repository is named. Git says so and never answers for the project."""
    registry, scratch = tools(package, "main"), package.data / "task_drives" / "main"
    registry.execute("run_command", {"cmd": ["git", "init", "-q", "mine"]})
    (scratch / "mine" / "deep").mkdir()
    own = (scratch / "mine" / ".git").resolve().as_posix()
    for words, folder, found in ((["-C", "mine"], scratch, True), (["--git-dir=mine/.git"], scratch, True),
                                 ([], scratch / "mine" / "deep", True), (["-C", "mine/deep"], scratch, False)):
        said = registry.execute("run_command", {"cmd": ["git", *words, "rev-parse", "--absolute-git-dir"], "cwd": str(folder)})
        assert (own in said, NO_REPOSITORY in said) == (found, not found), (words, said)


@ways("separator")
def test_a_marker_that_is_no_repository_opens_no_way_to_the_one_around(package):
    """Git passes over an empty ``.git`` and searches on above: the project's history was read and its commit undone."""
    registry, scratch = tools(package, "main"), package.data / "task_drives" / "main"
    before, files = package.theirs(), sorted(path.name for path in package.project.iterdir())
    top = ["git", "rev-parse", "--show-toplevel"]
    (scratch / "deep").mkdir(parents=True)
    (scratch / ".git").mkdir()
    for step in ("empty", "half made"):
        if step == "half made":
            (scratch / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        for name, args in (("vcs_revert", {"sha": "HEAD", "confirm": True}), ("run_command", {"cmd": top}),
                           ("run_command", {"cmd": top, "cwd": str(scratch / "deep")})):
            said = registry.execute(name, args)
            assert NO_REPOSITORY in said.lower() and "their two" not in said, (step, name, said)
    assert package.theirs() == before and sorted(path.name for path in package.project.iterdir()) == files
    registry.execute("run_command", {"cmd": ["git", "init", "-q"]})
    given = scratch / "given"
    git(package.project, "worktree", "add", "-q", "--detach", str(given))
    (given / "deep" / ".git").mkdir(parents=True)
    for folder, found in ((scratch / "deep", scratch), (given / "deep", given)):
        said = registry.execute("run_command", {"cmd": top, "cwd": str(folder)})
        assert f"\n{found.resolve().as_posix()}\n" in f"\n{said}\n", (folder, said)


@pytest.mark.parametrize("installed", [True, False], ids=["package", "checkout"])
@ways("plain", "separator", "named")
def test_the_copy_of_a_connection_test_is_a_repository_of_its_own(package, monkeypatch, installed):
    """With one named to the server by its shell, the project's unsaved files were committed there instead. Nothing here
    asks an engine: the session ends where it would open one."""
    from ouroboros import remote_engines
    from ouroboros.gateway import engine_connections
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if not installed:
        runs_from(monkeypatch, package.data.parent / "elsewhere")
    (package.project / "unsaved.py").write_text("# theirs\n", encoding="utf-8")
    before, seen = package.theirs(), []

    def no_engine(name, **_kwargs):
        copy, = (package.data / "state" / "remote_engines" / name / "test-session").iterdir()
        seen.append((git(copy, f"--git-dir={copy / '.git'}", f"--work-tree={copy}", "log", "--format=%s", "--name-only",
                         env={"GIT_INDEX_FILE": str(copy / ".git" / "index")}).split("\n")))
        raise ClaudexorUnavailable("stopped_here", "no engine in this test")

    monkeypatch.setattr(remote_engines, "gateway", no_engine)
    assert engine_connections.test_session("host", "codex")["code"] == "stopped_here"
    assert seen == [["Connection test", "", "README.md"]] and package.theirs() == before


@ways("plain", "separator", "named")
def test_gh_takes_no_repository_around_the_package_for_the_one_meant(package, tmp_path, monkeypatch):
    """Without a ``repo`` gh asks Git in its folder which repository that is, for an answer in text and for one captured
    into a file. A named repository and a selected Project's stay."""
    start, sent, origin = subprocess.Popen.__init__, [], "https://example.invalid/their/project"
    git(package.project, "remote", "set-url", "origin", origin)

    def as_gh(self, args, *rest, **kwargs):
        if args[0] == "gh":
            sent.append(args)
            args = ["git", "remote", "-v"]
        return start(self, args, *rest, **kwargs)

    def asked(task_id, target, kept, **metadata):
        ctx = make_ctx(package.body, package.data, task_id, is_direct_chat=True, task_metadata={
            "root_task_id": task_id, "work_kind": "owner", **metadata})
        answer = github._gh_run(["pr", "list"], ctx, **target, **kept)
        return answer.text + (answer.capture.path.read_text(encoding="utf-8") if answer.capture else "")

    monkeypatch.setattr(subprocess.Popen, "__init__", as_gh)
    (package.data / "task_drives" / "main").mkdir(parents=True)
    for kept in ({}, {"capture_to": tmp_path / "answer", "max_bytes": 4096}):
        for target in ({}, {"repo": ""}, {"repo": "somebody/else"}):
            said = asked("main", target, kept)
            assert NO_REPOSITORY in said and origin not in said, (target, kept, said)
        assert sent[-1][-2:] == ["--repo", "somebody/else"]
        assert origin in asked("room", {"repo": ""}, kept, _project_room_dir=str(package.project))


def test_a_saved_result_and_a_planned_file_belong_to_no_repository_above_the_data(package):
    """Their project may be a checkout of Ouroboros: a result saved in the data was then reviewed as Ouroboros's own code."""
    from ouroboros.review_body_fact import BODY_TRUE, BODY_UNKNOWN, body_fact, repository_root

    home = "https://example.invalid/ouroboros"
    git(package.project, "remote", "set-url", "origin", home)
    saved = package.data / "task_results" / "artifacts" / "main" / "source_handles"
    saved.mkdir(parents=True)
    for folder, body in ((saved, BODY_UNKNOWN), (package.project, BODY_TRUE)):
        assert body_fact(folder, system_repo=package.body, manifest={"managed_remote_url": home},
                         data_dir=package.data).body == body, folder
    assert repository_root(package.data / "task_drives" / "main" / "planned.py") is None


def test_a_checkout_of_the_address_uv_installed_from_is_ouroboros_itself(package):
    """A package has no manifest and no remote to name its source, only its installer's record. Without that a plan
    about such a checkout was judged as one about a stranger's project."""
    from ouroboros.review_body_fact import BODY_FALSE, BODY_TRUE, body_fact
    from ouroboros.tools.plan_ask import plan_is_body

    record = package.body.parent / "ouroboros-7.0.0.dist-info" / "direct_url.json"
    vcs, home = {"vcs": "git", "commit_id": COMMIT}, "https://them:hidden@Example.invalid/ouroboros.git"
    ctx = make_ctx(package.body, package.data, "main")
    package.started.clear()
    assert body_fact(package.body, system_repo=package.body).how == "dir" and not package.started, "no Git in the library"
    for remote, written, body in (
            ("git@example.invalid:ouroboros.git", {"url": home, "vcs_info": vcs}, BODY_TRUE),
            (home, {"url": "https://example.invalid/ouroboros", "vcs_info": vcs}, BODY_TRUE),
            ("https://example.invalid/another", {"url": home, "vcs_info": vcs}, BODY_FALSE),
            (home, {"url": home, "archive_info": {}}, BODY_FALSE), (home, {"url": home, "dir_info": {}}, BODY_FALSE),
            (home, {"url": home, "vcs_info": {**vcs, "vcs": "hg"}}, BODY_FALSE),
            (home, {"url": "https://[", "vcs_info": vcs}, BODY_FALSE), (home, {"url": None, "vcs_info": vcs}, BODY_FALSE)):
        git(package.project, "remote", "set-url", "origin", remote)
        record.write_text(json.dumps(written), encoding="utf-8")
        fact = body_fact(package.project, system_repo=package.body, data_dir=package.data)
        assert fact.body == body and "hidden" not in fact.detail, (remote, written, fact)
        assert plan_is_body(ctx, [str(package.project / "one.py")], system_root=package.body,
                            active_root=package.data)[0] is (body == BODY_TRUE), (remote, written)


def test_a_clone_of_the_folder_uv_installed_from_is_ouroboros_itself(package, tmp_path):
    """``uv tool install git+file:///srv/ouro``: a clone's own fetch address was followed on to that folder's hosted
    upstream and never compared with the record, so the clone was a stranger's, which ``treat_as_body`` cannot raise."""
    from ouroboros.review_body_fact import BODY_FALSE, BODY_TRUE, BODY_UNKNOWN, body_fact
    from ouroboros.tools.plan_ask import plan_is_body

    upstream = "https://example.invalid/upstream"
    source, other, clone = folders = [tmp_path / name for name in ("our source", "another", "clone")]
    for folder in folders:
        folder.mkdir()
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", upstream)
        git(folder, "commit", "-q", "--allow-empty", "-m", "one")
        git(folder, "worktree", "add", "-q", "--detach", str(tmp_path / f"{folder.name} copy"))
    address = source.as_uri()
    named = address.replace("file://", "file://them:hidden@")
    assert "%20" in address
    (package.body.parent / "ouroboros-7.0.0.dist-info" / "direct_url.json").write_text(json.dumps(
        {"url": named, "vcs_info": {"vcs": "git", "commit_id": COMMIT}}), encoding="utf-8")
    ctx = make_ctx(package.body, package.data, "main")

    def judged(folder):
        fact = body_fact(folder, system_repo=package.body, data_dir=package.data)
        assert "hidden" not in fact.detail, fact
        planned = plan_is_body(ctx, [str(folder / "one.py")], system_root=package.body, active_root=package.data)[0]
        assert planned is (fact.body == BODY_TRUE), fact
        return fact.body, fact.how

    package.started.clear()
    assert body_fact(source, system_repo=package.body).how == "managed_remote" and not package.started
    assert judged(source) == (BODY_TRUE, "managed_remote")
    ours = [address, named, str(source), "../our source", str(source / ".git"), (source / ".git").as_uri(),
            str(tmp_path / "our source copy")]
    try:
        (tmp_path / "link").symlink_to(source, target_is_directory=True)
        ours.append(str(tmp_path / "link"))
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:  # no privilege to make a link on this Windows runner
            raise
    for remote, said in (*((spelling, (BODY_TRUE, "remote_chain")) for spelling in ours),
                         (upstream, (BODY_FALSE, "remote_chain")), (other.as_uri(), (BODY_FALSE, "remote_chain")),
                         (str(other / ".git"), (BODY_FALSE, "remote_chain")),
                         (str(source).replace(" ", "%20"), (BODY_UNKNOWN, "unknown"))):  # Git decodes no plain path
        git(clone, "remote", "set-url", "origin", remote)
        assert judged(clone) == said, remote
    linked, sibling = tmp_path / "our source copy", tmp_path / "sibling"
    git(source, "worktree", "add", "-q", "--detach", str(sibling))
    record = package.body.parent / "ouroboros-7.0.0.dist-info" / "direct_url.json"
    for installed, related in ((source, (linked,)), (linked, (source, sibling))):
        # The installer's source may itself have a .git file pointing elsewhere.
        record.write_text(json.dumps({"url": installed.as_uri(), "vcs_info": {"vcs": "git", "commit_id": COMMIT}}),
                          encoding="utf-8")
        for folder in related:
            assert judged(folder) == (BODY_TRUE, "git_common_dir")
        assert judged(tmp_path / "another copy") == (BODY_FALSE, "remote_chain")
    for folder in (source, other):
        git(folder, "remote", "remove", "origin")
    assert judged(sibling) == (BODY_TRUE, "git_common_dir")
    assert judged(tmp_path / "another copy") == (BODY_UNKNOWN, "unknown")
    record.write_text(json.dumps({"url": address, "vcs_info": {"vcs": "git", "commit_id": COMMIT}}), encoding="utf-8")
    assert judged(linked) == (BODY_TRUE, "git_common_dir")


def test_a_file_address_names_the_folder_git_reads_there():
    from ouroboros.review_body_fact import _file_url_path

    for address, windows, path in (
            ("file:///C:/our%20source", True, "C:/our source"), ("file://localhost/C:/ouro", True, "C:/ouro"),
            ("file://C:/ouro", True, "C:/ouro"), ("file://them:hidden@server/share/ouro", True, "//server/share/ouro"),
            ("file://them:hidden@server/srv/ouro", False, "/srv/ouro"), ("file:///C:/ouro", False, "/C:/ouro")):
        assert _file_url_path(address, windows=windows) == path, address
    for address in ("file://server", "file:///srv/%FF"):
        with pytest.raises(ValueError):
            _file_url_path(address, windows=False)


@pytest.mark.skipif(os.name == "nt", reason="managed execution requires a POSIX host")
def test_a_folder_of_the_work_is_not_the_installers_folder_of_the_same_name(package, tmp_path, monkeypatch):
    """A clone in the container names its origin by the container's address, which here is another folder's address on
    the service. Only the folder it is mapped from is compared with the record."""
    from ouroboros.review_body_fact import BODY_FALSE, BODY_TRUE, body_fact
    from ouroboros.workspace_executor_paths import PathMapping

    room, service = tmp_path.resolve() / "room", tmp_path.resolve() / "service"
    for folder in (room / "ouro", service / "ouro", room / "clone"):
        folder.mkdir(parents=True)
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", "https://example.invalid/upstream")
    monkeypatch.setattr(work_domain, "_domain", lambda: SimpleNamespace(
        work_roots=((str(room), str(service)),), executor=SimpleNamespace(mappings=(PathMapping(room, str(service)),))))
    monkeypatch.setattr(work_domain, "run_in_work", lambda argv, *, cwd, env, **_: subprocess.run(
        argv, cwd=cwd, env=env, capture_output=True, timeout=5))
    record = package.body.parent / "ouroboros-7.0.0.dist-info" / "direct_url.json"
    for source, body in ((service / "ouro", BODY_FALSE), (room / "ouro", BODY_TRUE)):
        record.write_text(json.dumps({"url": source.as_uri(), "vcs_info": {"vcs": "git", "commit_id": COMMIT}}),
                          encoding="utf-8")
        for named in (service / "ouro", service / "ouro" / ".git"):
            git(room / "clone", "remote", "set-url", "origin", named.as_uri())
            fact = body_fact(room / "clone", system_repo=package.body, data_dir=package.data)
            assert (fact.body, fact.how) == (body, "remote_chain"), (named, fact)


def test_a_review_of_the_package_names_its_commit_and_says_that_nothing_was_compared(package, monkeypatch):
    """No Git reads the library, so two empty answers once passed for files that did not change under the review."""
    from ouroboros.review_ledger import load_record
    from ouroboros.tools.review_change import run_system_review

    monkeypatch.setenv("OUROBOROS_MODEL", "openai/main-model")
    monkeypatch.setattr("ouroboros.deep_self_review.run_deep_self_review",
                        lambda *_args, **_kwargs: ("REPORT", {"resolved_model": "openai/main-model"}))
    package.started.clear()
    result = run_system_review(make_ctx(package.body, package.data, "root-1"))
    record = load_record(package.data, result["record_id"])
    subject, reasons = record["subject"], record["verdict"]["degraded_reasons"]
    assert (subject["base"], subject["head"], subject["tree_sha"]) == (COMMIT, COMMIT, "")
    assert [reason.partition(":")[0] for reason in reasons if reason.startswith("system_tree")] == [
        "system_tree_comparison_unavailable"]
    assert result["report_delivered"] and not package.started, "no Git in the library"


def test_a_checkout_started_with_another_name_of_the_package_serves_itself(package, tmp_path, monkeypatch):
    """A link, or a spelling the volume takes for the same folder, passed for a checkout: its start would have
    initialized or reset the library. A checkout named through a link keeps the name it was given."""
    checkout, installed, linked = tmp_path / "checkout", tmp_path / "current", tmp_path / "mine"
    (checkout / "packaging").mkdir(parents=True)
    for link, target in ((installed, package.body), (linked, checkout)):
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            pytest.skip("creating links needs an additional privilege on this Windows runner")
    runs_from(monkeypatch, checkout)
    cased = package.body.with_name(PACKAGE_FOLDER.upper())
    for named in (installed, package.body / "ouroboros" / "..", *([cased] if cased.exists() else [])):
        shell = {"OUROBOROS_REPO_DIR": str(named), "OUROBOROS_APP_ROOT": str(tmp_path), "OUROBOROS_DATA_DIR": "data"}
        assert launch_roots.configured_roots(shell).repo_dir == tmp_path / "repo", named
        assert launch_roots.direct_entry_environment(checkout, shell) == {"OUROBOROS_REPO_DIR": str(checkout)}, named
    for named in (linked, checkout, tmp_path / "not-yet"):
        shell["OUROBOROS_REPO_DIR"] = str(named)
        assert str(launch_roots.configured_roots(shell).repo_dir) == str(named)
        assert launch_roots.direct_entry_environment(checkout, shell) == {}, named


@ways("plain", "separator", "named")
def test_a_reviews_file_list_and_deleted_text_are_of_the_reviewed_repository(package, monkeypatch):
    """The repository a shell named to the server answered for a task's own: its files, status and staged change were
    read, and the text a change deleted was looked for in it. A checkout's own start keeps the index it was given."""
    from ouroboros.tools import review_binary_context as binary
    from ouroboros.tools import review_brief_coupling as coupling
    from ouroboros.tools import review_file_pack as pack
    from ouroboros.tools.review_file_pack import list_git_tracked_paths

    mine = package.data / "task_drives" / "main" / "mine"
    mine.mkdir(parents=True)
    for name in ("one.py", "kept.py"):  # their project has a one.py as well
        (mine / name).write_bytes(f"# my {name}\n".encode())
    for words in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A"], ["commit", "-qm", "mine"],
                  ["rm", "-q", "one.py"]):
        git(mine, *words, env=ITSELF)
    (mine / "new.bin").write_bytes(b"\0mine")
    git(mine, "add", "new.bin", env=ITSELF)
    before = package.theirs()
    row = {"root": "active_workspace", "path": "one.py", "disposition": "deleted",
           "coverage_basis": "preimage_unavailable", "preimage": "HEAD:one.py"}
    stored, store = [], coupling._store_review_source
    monkeypatch.setattr(coupling, "_store_review_source", lambda *args, **kwargs: stored.append(args[2]) or store(*args, **kwargs))
    coupling.build_retrieving_brief(mine, coupling.BriefInputs(
        commit_message="drop one", diff_text="", required_sources=[row], task_id="main", source_root=str(package.data),
        layer="core", model="api/m", slot_id="s"))
    assert stored[:1] == [b"# my one.py\n"], row
    assert list_git_tracked_paths(mine) == ["kept.py", "new.bin"]
    assert sorted(pack.list_changed_paths_from_git_status(mine)) == ["new.bin", "one.py"]
    assert pack._git_blob_text(mine, "HEAD:one.py").strip() == "# my one.py"
    assert "-# my one.py" in binary.capture_staged_diff(mine)
    blob = git(mine, "rev-parse", ":new.bin", env=ITSELF)
    assert binary.staged_path_is_binary(mine, "new.bin") and blob in binary.render_staged_binary_metadata(mine, "new.bin")
    for outside in (mine.parent, package.body):  # a task's folder without a repository, then the library
        package.started.clear()
        for read in (list_git_tracked_paths, pack.list_changed_paths_from_git_status):
            with pytest.raises(RuntimeError, match="exit 128"):  # in whatever language Git says it
                read(outside)
        with pytest.raises(binary.StagedDiffUnavailable):
            binary.capture_staged_diff(outside)
        assert not pack._git_blob_text(outside, "HEAD:one.py")
        assert binary.render_staged_binary_metadata(outside, "one.py") is None
    assert not package.started, "no Git in the library"
    assert package.theirs() == before

    runs_from(monkeypatch, package.data.parent / "elsewhere")  # a source checkout, started with an index of its own
    for name, value in (("GIT_DIR", mine / ".git"), ("GIT_WORK_TREE", mine), ("GIT_INDEX_FILE", package.data / "index")):
        monkeypatch.setenv(name, str(value))
    git(mine, "read-tree", "HEAD")
    assert list_git_tracked_paths(mine) == ["kept.py", "one.py"] and binary.capture_staged_diff(mine) == ""
    assert pack._git_blob_text(mine, ":one.py").strip() == "# my one.py"


def test_the_limit_is_on_the_library_and_the_data_and_only_a_package_sets_one(package, tmp_path, monkeypatch):
    fence, given = "GIT_CEILING_DIRECTORIES", {"GIT_CEILING_DIRECTORIES": "/kept"}
    data = package.data.resolve()
    scratch = data / "task_drives" / "main"
    child = data / "state" / "headless_tasks" / "child" / "data" / "task_drives" / "child"
    for folder, limit in ((scratch, data), (scratch / "deep", data), (child, data), (data, data.parent),
                          (package.body, package.body.parent.resolve())):
        folder.mkdir(parents=True, exist_ok=True)
        assert workspace_admission.package_git_env(folder, given) == {fence: f"{limit}{os.pathsep}/kept"}, folder
        assert not workspace_admission.has_git_metadata(folder)
    from ouroboros.review_state import make_repo_key

    assert make_repo_key(package.body) == str(package.body.resolve()), "nor is their project its place in the reviews"
    assert make_repo_key(scratch) == str(scratch)
    alias = package.data.with_name("DATA") / "task_drives" / "main"
    if alias.exists():  # Git compares the entry with the spelling the volume keeps
        said = subprocess.run(["git", "log", "-1"], cwd=alias, env=workspace_admission.package_git_env(alias),
                              capture_output=True, text=True)
        assert NO_REPOSITORY in said.stderr and not said.stdout
    for folder in (package.project, None):
        assert workspace_admission.package_git_env(folder, given) is given, folder
    assert given == {fence: "/kept"}

    runs_from(monkeypatch, tmp_path / "checkout")  # a source checkout's own tasks search as they always did
    assert workspace_admission.package_git_env(scratch, given) is given
    assert workspace_admission.has_git_metadata(scratch)
    assert make_repo_key(scratch) == str(package.project.resolve())


def test_a_restart_writes_no_file_for_an_older_version(package):
    """No Git here can read the recorded commit, and unreadable once meant older: the bindings went out to a file and
    no task could be bound until they came back."""
    from ouroboros import projects_registry

    def bind(task_id):
        return projects_registry.bind_task_to_project(package.data, task_id, "alpha", origin={"absent": "system"})["task_id"]

    assert bind("t1") == "t1" and store_switch.rev_parse(package.body, "HEAD") == COMMIT
    assert store_switch.restart_preflight(package.data, package.body) == ""
    assert store_switch.switch_at_restart(package.data, package.body, STOPPED)["status"] == "no_intent"
    assert not store_bindings.legacy_path(package.data).exists() and package.started == []
    assert bind("t2") == "t2"


@pytest.mark.parametrize("empty", [False, True], ids=["pending", "empty"])
def test_a_switch_an_earlier_checkout_left_in_this_data_waits_for_that_checkout(package, empty):
    from ouroboros import claudexor_runtime

    store_switch.record_switch_intent(package.data, target_sha="c" * 40, target_ref="v1.0", reason="owner rollback",
                                      door="ui_rollback")
    if empty:
        (package.data / store_switch.INTENT_REL).write_bytes(b"{}")

    def files():
        return {path: path.read_bytes() for path in (package.data / "state").iterdir() if path.is_file()}

    kept = files()
    assert store_switch.restart_preflight(package.data, package.body) == ""
    assert server_restart._next_generation_pin() == claudexor_runtime.load_runtime_pin(), "its own engine, not that one's"
    assert store_switch.switch_at_restart(package.data, package.body, STOPPED)["message"] == deployment_policy.PACKAGED_STATUS
    assert store_switch.resume_pending_switch(package.data, repo_dir=package.body)["status"] == "packaged_installation"
    assert files() == kept and package.started == []
    assert not store_bindings.legacy_path(package.data).exists()


@pytest.mark.parametrize("args", [
    {"deterministic_only": True, "source": "worktree"},
    {"deterministic_only": True, "source": "index"},
    {"reviewer": "some-reviewer"},
], ids=["worktree", "index", "paid look"])
def test_a_preflight_look_at_the_package_says_there_is_no_worktree(package, args):
    said = tools(package, "main").execute("preflight_review", args)
    assert said.startswith("⚠️ PACKAGED_INSTALLATION") and "source checkout" in said, said
    assert package.started == []
