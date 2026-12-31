"""Tests for ouroboros/tools/git_rollback.py: the preview, and the confirmed call as a
``rollback_request`` the supervisor answers through the UI Rollback door (P4-S)."""

import pathlib
import queue
import subprocess

import pytest

from ouroboros.tools.registry import ToolContext


@pytest.fixture
def ctx(tmp_path):
    """Minimal ToolContext pointing at a temporary git repo."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, capture_output=True)
    (repo / "f.txt").write_text("init")
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, capture_output=True)
    return ToolContext(repo_dir=str(repo), drive_root=str(tmp_path / "data"))


def test_rollback_empty_target(ctx):
    from ouroboros.tools.git_rollback import _rollback_to_target
    result = _rollback_to_target(ctx, target="", confirm=True)
    assert "ROLLBACK_ERROR" in result
    assert "required" in result


def test_rollback_preview_valid_sha(ctx):
    from ouroboros.tools.git_rollback import _rollback_to_target
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ctx.repo_dir, capture_output=True, text=True,
    ).stdout.strip()
    result = _rollback_to_target(ctx, target=sha, confirm=False)
    assert "Will reset" in result
    assert sha[:8] in result
    assert "confirm=true" in result


def test_rollback_preview_invalid_target(ctx):
    from ouroboros.tools.git_rollback import _rollback_to_target
    result = _rollback_to_target(ctx, target="nonexistent_tag_xyz", confirm=False)
    assert "ROLLBACK_ERROR" in result
    assert "Cannot resolve" in result


def test_rollback_confirm_emits_the_request_and_answers_requested(ctx):
    """A confirmed call resets nothing in the worker: one ``rollback_request`` event, bound to
    the resolved SHA, reaches the supervisor; the answer says the request was taken."""
    from ouroboros.tools.git_rollback import _rollback_to_target
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ctx.repo_dir, capture_output=True, text=True).stdout.strip()
    ctx.event_queue = queue.Queue()
    ctx.task_id = "task-1"
    result = _rollback_to_target(ctx, target="HEAD", confirm=True)
    assert "requested" in result and sha[:8] in result and "ROLLBACK_ERROR" not in result
    event = ctx.event_queue.get_nowait()
    assert event["type"] == "rollback_request" and event["target"] == "HEAD" and event["target_sha"] == sha
    assert event["reason"] == "agent_rollback_tool" and event["task_id"] == "task-1" and event["ts"]
    assert ctx.event_queue.empty() and getattr(ctx, "pending_restart_reason", None) is None
    assert subprocess.run(["git", "status", "--porcelain"], cwd=ctx.repo_dir, capture_output=True, text=True).stdout == ""


def test_preview_and_confirm_say_the_engine_and_bind_the_commit_the_preview_named(ctx, monkeypatch):
    """Item 28a: the preview and the confirmed answer carry what Restore's dialog says
    (``update_impact.engine_impact``); ``confirm=true`` proceeds as before (the owner chose warning, never
    refusal); an annotated tag is executed as the commit it named, never as a ref that may move."""
    from ouroboros import update_impact
    from ouroboros.tools.git_rollback import _rollback_to_target

    repo = ctx.repo_dir
    subprocess.run(["git", "tag", "-a", "v1", "-m", "release v1"], cwd=repo, capture_output=True, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    tag_object = subprocess.run(["git", "rev-parse", "v1"], cwd=repo, capture_output=True, text=True).stdout.strip()
    assert tag_object != commit
    asked = []
    said = ["Claudexor 6.6.4 is serving now. The selected version pins the older 6.6.3, so 6.6.4 keeps serving.",
            "Main runs on this engine, so Main does not answer while it cannot start."]
    monkeypatch.setattr(update_impact, "engine_impact", lambda repo_dir, sha: asked.append(sha) or {"lines": said})
    preview = _rollback_to_target(ctx, target="v1", confirm=False)
    assert f"Claudexor on this computer after this change:\n  {said[0]}\n  {said[1]}\n" in preview
    assert "confirm=true" in preview and commit[:8] in preview
    ctx.event_queue, ctx.task_id = queue.Queue(), "task-1"
    answer = _rollback_to_target(ctx, target="v1", confirm=True)
    assert "requested" in answer and said[0] in answer and said[1] in answer and "ROLLBACK_ERROR" not in answer
    event = ctx.event_queue.get_nowait()
    assert event["target"] == "v1" and event["target_sha"] == commit, "the commit the preview named, not the tag object"
    assert asked == [commit, commit]
    monkeypatch.setattr(update_impact, "engine_impact", lambda repo_dir, sha: {"lines": []})
    assert "Claudexor on this computer" not in _rollback_to_target(ctx, target="v1", confirm=False)


def test_a_check_that_failed_says_it_could_not_check_instead_of_staying_silent(ctx, monkeypatch):
    """Defect 10 of #6668: when an impact helper's check itself fails, the tool says one line that it
    could not check, in the preview and in the confirmed answer — never the empty text that reads as
    "nothing changes". A check that succeeds and finds nothing changes stays silent."""
    from ouroboros import remote_engines, update_impact
    from ouroboros.tools.git_rollback import _rollback_to_target

    def boom(*_args, **_kwargs):
        raise RuntimeError("check unavailable")

    monkeypatch.setattr(update_impact, "engine_impact", boom)
    monkeypatch.setattr(update_impact, "records_impact", boom)
    monkeypatch.setattr(remote_engines, "target_kinds", boom)
    preview = _rollback_to_target(ctx, target="HEAD", confirm=False)
    assert "The effect on this computer's engine could not be checked." in preview
    assert "Whether the saved model calls can be read could not be checked." in preview
    assert "The effect on connected computers could not be checked." in preview
    assert "ROLLBACK_ERROR" not in preview and "confirm=true" in preview
    ctx.event_queue, ctx.task_id = queue.Queue(), "task-1"
    answer = _rollback_to_target(ctx, target="HEAD", confirm=True)
    assert "could not be checked" in answer and "requested" in answer and "ROLLBACK_ERROR" not in answer
    assert ctx.event_queue.get_nowait()["type"] == "rollback_request"
    # the empty case is still silent: nothing changes says nothing
    monkeypatch.setattr(update_impact, "engine_impact", lambda repo_dir, sha: {"lines": []})
    monkeypatch.setattr(update_impact, "records_impact", lambda repo_dir, sha: {"lines": []})
    monkeypatch.setattr(remote_engines, "target_kinds", lambda repo_dir, sha: [])
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda kinds: {"lines": []})
    quiet = _rollback_to_target(ctx, target="HEAD", confirm=False)
    assert "could not be checked" not in quiet
    assert "Claudexor on this computer" not in quiet
    assert "Saved model calls" not in quiet and "Connected computers" not in quiet


def test_a_retag_between_preview_and_confirm_cannot_change_what_runs(ctx):
    """Item 28 (Astra C5): the preview names the full commit and the confirmation to send, ``target=<that commit>``,
    so a tag moved after the person or the mind read the warning executes nothing else; the request is named by what
    was asked. A direct confirmed call stays authorized and runs what its target names then."""
    from ouroboros.tools.git_rollback import _rollback_to_target

    repo = ctx.repo_dir

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    git("tag", "-a", "v1", "-m", "release v1")
    previewed = git("rev-parse", "HEAD")
    preview = _rollback_to_target(ctx, target="v1", confirm=False)
    assert f"({previewed})" in preview
    assert f'call again with target="{previewed}" and confirm=true' in preview
    (pathlib.Path(repo) / "f.txt").write_text("moved", encoding="utf-8")
    git("commit", "-qam", "later")
    git("tag", "-f", "-a", "v1", "-m", "release v1, moved")
    moved = git("rev-parse", "v1^{commit}")
    assert moved != previewed
    ctx.event_queue, ctx.task_id = queue.Queue(), "task-1"
    assert "requested" in _rollback_to_target(ctx, target=previewed, confirm=True)
    event = ctx.event_queue.get_nowait()
    assert event["target_sha"] == previewed and event["target"] == previewed, "what the preview named, as named"
    _rollback_to_target(ctx, target="v1", confirm=True)  # a direct confirmed call: what v1 names now
    assert ctx.event_queue.get_nowait()["target_sha"] == moved


def test_the_preview_says_an_engine_effect_that_could_not_be_checked(ctx, monkeypatch):
    """The commit is local but its pin and remote capability are unknown. Both warnings allow confirmation."""
    from ouroboros import claudexor_daemon, config, store_switch, update_impact, work_domain
    from ouroboros.git_observation import TargetReadError
    from ouroboros.tools.git_rollback import _rollback_to_target

    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)
    run, reads = work_domain.run, []

    def observe(cmd, **kwargs):
        reads.append((cmd[1], kwargs.get("env") or {}))
        return run(cmd, **kwargs)

    def unreadable(*_args):
        raise TargetReadError("remote capability blob unavailable locally")

    monkeypatch.setattr(work_domain, "run", observe)
    monkeypatch.setattr(store_switch, "target_file_bytes", unreadable)
    monkeypatch.setattr(config, "load_settings", lambda **_kw: {"OUROBOROS_MODEL": "claudexor@vps::codex=gpt-6"})
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda **_kw: True)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: pytest.fail("no pin, no handshake"))
    monkeypatch.setattr(update_impact, "main_on_owned_engine", lambda: None)
    preview = _rollback_to_target(ctx, target="HEAD", confirm=False)  # this repository has no pin file
    assert ("Claudexor on this computer after this change:\n  The engine effect of this change could not be checked: "
            "the selected version's Claudexor pin could not be read.") in preview
    assert "confirm=true" in preview and "ROLLBACK_ERROR" not in preview
    assert "Main runs on vps" in preview and "may be refused" in preview
    assert {"rev-parse", "log"} <= {command for command, _ in reads}
    preview_reads = len(reads)
    ctx.event_queue, ctx.task_id = queue.Queue(), "task-1"
    answer = _rollback_to_target(ctx, target="HEAD", confirm=True)
    assert "pin could not be read" in answer and "may be refused" in answer
    assert ctx.event_queue.get_nowait()["type"] == "rollback_request"
    assert any(command == "rev-parse" for command, _ in reads[preview_reads:])
    for _, env in reads:
        assert env["GIT_NO_LAZY_FETCH"] == "1" and env["GIT_ALLOW_PROTOCOL"] == ""


def test_rollback_confirm_failure(ctx):
    from ouroboros.tools.git_rollback import _rollback_to_target
    ctx.event_queue = queue.Queue()
    result = _rollback_to_target(ctx, target="badref", confirm=True)
    assert "ROLLBACK_ERROR" in result and "Cannot resolve" in result
    assert ctx.event_queue.empty()


def test_rollback_confirm_without_a_supervisor_is_an_error(ctx):
    """No event queue (no supervisor): the tool refuses instead of resetting on its own."""
    from ouroboros.tools.git_rollback import _rollback_to_target
    ctx.event_queue = None
    result = _rollback_to_target(ctx, target="HEAD", confirm=True)
    assert "ROLLBACK_ERROR" in result and "UI Rollback" in result


def test_get_tools_exports():
    from ouroboros.tools.git_rollback import get_tools
    tools = get_tools()
    assert len(tools) == 1
    assert tools[0].name == "vcs_rollback"
    schema = tools[0].schema
    assert "target" in schema["parameters"]["properties"]
    assert "confirm" in schema["parameters"]["properties"]


def test_rollback_in_catalog_and_callable_via_door():
    """vcs_rollback is registered, visible in the catalog, and reachable via call_tool."""
    import pathlib, tempfile
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tool_policy import initial_tool_schemas
    with tempfile.TemporaryDirectory() as d:
        reg = ToolRegistry(repo_dir=pathlib.Path(d), drive_root=pathlib.Path(d))
        all_names = {s["function"]["name"] for s in reg.schemas()}
        standing_names = {s["function"]["name"] for s in initial_tool_schemas(reg)}
        assert "vcs_rollback" in all_names
        assert "call_tool" in standing_names
