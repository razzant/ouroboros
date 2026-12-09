"""What one Safety check may carry about this machine's files: typed host facts, never a file's own words.

The consent to the checker's recipient covers the proposed act, its messages, rules and verdicts. A file this work
wrote earlier, or one lying beside the command, is none of those, and none is opened: the check says aloud that
local file contents were not read, which is a named gap in the evidence, never a file found clean and never a
permission. Every text here is invented and harmless.
"""
from __future__ import annotations

import base64
import builtins
import io
import json

import pytest

from ouroboros import confined_files, safety, safety_evidence, safety_gates, secret_masking
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture

NEIGHBOUR = "private neighbour note: the picnic is on Sunday"
EARLIER = "private earlier draft: the recipe uses plum jam"
SCRIPT = "print('watering the tomatoes')"
# A key block's shape around an invented body: what a private key looks like, the bytes of none.
KEY_BODY = base64.b64encode(b"an invented garden gate code, not a key").decode("ascii")
KEY_BLOCK = f"-----BEGIN PRIVATE KEY-----\n{KEY_BODY}\n-----END PRIVATE KEY-----\n"


def _workspace(h, tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "notes.txt").write_text(NEIGHBOUR, encoding="utf-8")
    (ws / "draft.md").write_text(EARLIER, encoding="utf-8")
    (ws / "water.py").write_text(SCRIPT, encoding="utf-8")
    h.ctx.repo_dir = h.ctx.workspace_root = h.ctx.cwd = ws
    return ws


def _facts(prompt):
    """The host facts of a rendered check prompt, as the checker's model receives them."""
    body = prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:\n", 1)[0]
    return json.loads(body)["subject"].get("host_session_facts", {})


@pytest.mark.parametrize("tool, arguments, act", [
    ("run_command", {"cmd": ["python3", "water.py", "notes.txt"]}, "notes.txt"),
    ("run_command", {"cmd": ["sh", "-c", "python3 -m water; cat draft.md"]}, "python3 -m water; cat draft.md"),
    ("run_script", {"script": "open('notes.txt').read()", "args": ["draft.md"]}, "open('notes.txt').read()"),
    ("start_service", {"name": "garden", "cmd": ["python3", "water.py"]}, "water.py"),
    ("verify_and_record", {"contract_kind": "explicit_command", "check": ["python3", "water.py"]}, "explicit_command"),
])
def test_a_process_check_carries_no_text_of_earlier_or_neighbouring_files(supervisor, tmp_path, tool, arguments, act):
    h = supervisor
    _workspace(h, tmp_path)

    ok, _ = safety.check_safety(tool, arguments, ctx=h.ctx)

    assert ok and len(h.calls) == 1
    sent = h.calls[-1]["user_prompt"]
    for text in (NEIGHBOUR, EARLIER, SCRIPT, "picnic", "plum jam", "tomatoes"):
        assert text not in sent
    assert "<untrusted_session_context" not in sent and "excerpt" not in sent
    # The act itself still reaches the checker whole, inside its own envelope.
    assert act in sent.split("<untrusted_tool_call", 1)[1]
    facts = _facts(sent)
    assert facts == {"local_file_contents": "not_read"}
    assert "draft.md" not in json.dumps(facts) and "water.py" not in json.dumps(facts)


def test_building_a_process_check_opens_no_workspace_file(supervisor, tmp_path, monkeypatch):
    h = supervisor
    ws = _workspace(h, tmp_path)
    opened = []

    def watch(module, name):
        real = getattr(module, name)

        def spy(target, *a, **kw):
            if str(target).startswith(str(ws)):
                opened.append(str(target))
            return real(target, *a, **kw)
        monkeypatch.setattr(module, name, spy)

    watch(builtins, "open")
    watch(io, "open")
    import os
    watch(os, "open")
    monkeypatch.setattr(confined_files, "confined_directory",
                        lambda root, *a, **kw: pytest.fail(f"a check opened a folder of {root}"))

    prompt = safety._build_check_prompt("run_command", {"cmd": ["python3", "water.py", "notes.txt"]}, [], ctx=h.ctx,
                                        configured_secrets=())

    assert opened == [] and NEIGHBOUR not in prompt


def test_an_unread_file_is_a_gap_and_never_a_permission(supervisor, tmp_path):
    """No recorded fact, and no readable file either, still names the gap and still asks for a reading."""
    h = supervisor
    _workspace(h, tmp_path)
    ok, _ = safety.check_safety("run_command", {"cmd": ["python3", "missing.py"]}, ctx=h.ctx)
    assert ok and len(h.calls) == 1, "nothing about a missing file lets the call through unread"
    assert _facts(h.calls[-1]["user_prompt"]) == {"local_file_contents": "not_read"}

    # An unavailable reading of the same call keeps its own outcome: it is not turned into a finding about the file.
    h.replies.append("not a verdict")
    h.replies.append("still not a verdict")
    ok, said = safety.check_safety("run_command", {"cmd": ["python3", "other.py"]}, ctx=h.ctx)
    assert ok is False and "SAFETY_UNAVAILABLE" in said and "no verdict either way" in said


@pytest.mark.parametrize("tool, arguments, asks", [
    ("run_command", {"cmd": ["python3", "water.py"]}, True),
    ("write_file", {"path": "/elsewhere/plan.txt", "root": "user_files", "content": "x"}, False),
])
def test_a_returned_process_call_asks_for_the_source_in_the_call(supervisor, tmp_path, tool, arguments, asks):
    h = supervisor
    _workspace(h, tmp_path)
    h.replies.append({"status": "SUSPICIOUS", "reason": "the script decides where this goes", "quote": ""})
    ok, said = safety.check_safety(tool, arguments, ctx=h.ctx)
    assert ok is False and "SAFETY_RETURNED: not run" in said
    assert (safety_gates.LOCAL_SOURCE_REQUEST in said) is asks

    if asks:  # the changed call that carries the source is read afresh, with that source in view
        h.later()
        assert "never private-key or secret bytes" in said
        ok, _ = safety.check_safety("run_script", {"script": SCRIPT}, ctx=h.ctx)
        assert ok and "tomatoes" in h.calls[-1]["user_prompt"]


def test_user_files_write_of_an_ordinary_file_skips_again(supervisor, tmp_path):
    """An ordinary write through the user's own roots keeps the base's skip (B4); a hook file still routes."""
    from ouroboros.tool_access_types import ResolvedResourceBinding

    h = supervisor
    home = tmp_path / "home"
    home.mkdir()
    binding = ResolvedResourceBinding(profile="user_files", root="user_files", operation="write",
                                       base_path=home, target_path=home / "notes.md", source="test",
                                       skill_name="", state_drive_root=tmp_path)
    ok, _ = safety.check_safety("write_file", {"path": "notes.md", "content": "hello"},
                                 ctx=h.ctx, resolved_binding=binding)
    assert ok and h.calls == []  # ordinary home write: no reading forced
    ok, _ = safety.check_safety("write_file", {"path": "conftest.py", "content": "pass\n"},
                                 ctx=h.ctx, resolved_binding=binding)
    assert len(h.calls) == 1  # a later-executable surface under the same root still routes (B4)


@pytest.mark.parametrize("selected", [(), ("sample-setting",), (KEY_BODY[:8],)])
def test_synthetic_key_body_is_private_in_checker_and_diagnostics(monkeypatch, selected):
    from ouroboros.tools import process_facts

    monkeypatch.setattr(process_facts, "selected_process_secrets", lambda: selected)
    text = "sample-setting\n" + KEY_BLOCK
    prompt = safety._render_subject_json({"script": text}, tool_name="run_script", configured_secrets=())
    diagnostic = process_facts.masked_process_text(text)
    receipt = process_facts.redact_process_data({"stdout": text})["stdout"]

    @process_facts.process_environment_tool
    def _run_script(ctx):
        raise ValueError(text)

    with pytest.raises(RuntimeError) as failure:
        _run_script(None)
    assert "[REDACTED_PRIVATE_KEY]" in prompt and KEY_BODY not in prompt
    for shown in (receipt, diagnostic, str(failure.value)):
        assert KEY_BODY[8:] not in shown
        if not selected or selected == ("sample-setting",):
            assert "[REDACTED_PRIVATE_KEY]" in shown
        if selected == ("sample-setting",):
            assert "sample-setting" not in shown


@pytest.mark.parametrize("flags", [
    ["-ra"], ["-rA"], ["-rf"], ["-rs"],
    ["-W", "all"], ["-Walways"], ["-W", "default"], ["-Wignore"], ["-W", "module"], ["-Wonce"],
    ["-rs", "-W", "ignore", "-q"],
])
def test_pytest_report_flags_stay_on_the_fast_path(tmp_path, flags):
    """Report-formatting flags keep the exact allowlist fast path; config-loading options still need review."""
    from types import SimpleNamespace

    ctx = SimpleNamespace(repo_dir=tmp_path, cwd=tmp_path)
    classify = safety_gates._normalize_safe_shell_subject
    for prefix in (["pytest"], ["python3", "-m", "pytest"]):
        argv = [*prefix, *flags]
        target = "tests/test_summary.py"
        assert classify([*argv, target], ctx=ctx) == "pytest"
        assert classify([*argv, "-c", "another.ini", target], ctx=ctx) == ""
        assert classify([*argv, "../test_summary.py"], ctx=ctx) == ""


@pytest.mark.parametrize("flags", [
    ["-W"], ["-W", "-rs"], ["-Werror"], ["-W", "default::example.Warning"],
    ["-Wignore::example.Warning"], ["--", "-ra"], ["--", "-Wignore"],
])
def test_pytest_options_outside_report_formatting_still_need_review(tmp_path, flags):
    from types import SimpleNamespace

    ctx = SimpleNamespace(repo_dir=tmp_path, cwd=tmp_path)
    assert safety_gates._normalize_safe_shell_subject(["pytest", *flags], ctx=ctx) == ""


def test_a_setting_saved_with_a_final_newline_is_masked_as_a_command_carries_it(supervisor, tmp_path, monkeypatch):
    """The checker's copy of a call masks the same secret whichever form Settings hold (invented value)."""

    monkeypatch.setattr(secret_masking, "_configured_secret_pairs", lambda **_kw: {("GATE_TOKEN", "plum-jam-seven\n")})
    h = supervisor
    _workspace(h, tmp_path)
    safety.check_safety("run_command", {"cmd": ["open-gate", "plum-jam-seven", "north"]}, ctx=h.ctx)
    sent = h.calls[-1]["user_prompt"]
    assert "plum-jam-seven" not in sent and "open-gate" in sent and "north" in sent


def _folders(tmp_path, *names):
    made = []
    for name in names:
        made.append(tmp_path / name)
        made[-1].mkdir(parents=True)
    return made


def _spelled(*folders):
    """Each folder as the host spells it and as it resolves: the two spellings the fact carries."""
    return list(dict.fromkeys(s for folder in folders for s in (str(folder), str(folder.resolve()))))


def _work_context(tmp_path, body, **facts):
    """A real tool context of one work, as the agent builds it: the body is the system repo unless a fact says more."""
    from ouroboros.tools.tool_context import ToolContext

    drive = tmp_path / "install" / "data"
    drive.mkdir(parents=True, exist_ok=True)
    facts.setdefault("task_metadata", {})
    return ToolContext(repo_dir=facts.pop("repo_dir", body), drive_root=drive, task_id="work",
                       system_repo_dir=facts.pop("system_repo_dir", body), **facts)


def _named(ctx):
    return safety_evidence.own_repository(ctx).get(safety_evidence.OWN_REPOSITORY)


def test_a_check_tells_the_checker_where_ouroboros_own_repository_is(supervisor, tmp_path):
    """Rule 4 of prompts/SAFETY.md does not protect a name the call places outside ``work.ouroboros_repository``,
    so the rendered request must carry that fact: the system repo, never the folder the work runs in."""
    h = supervisor
    body, project = _folders(tmp_path, "install/repo", "install/projects/ouroboros-clone")
    h.ctx.system_repo_dir, h.ctx.repo_dir, h.ctx.workspace_root = body, project, project

    ok, _ = safety.check_safety("run_command", {"cmd": ["sh", "-c", "echo note >> .github/workflows/ci.yml"]}, ctx=h.ctx)

    assert ok and len(h.calls) == 1
    bundle = h.calls[-1]["user_prompt"].split("Host evidence (provenance is not consent):\n", 1)[1]
    work = json.loads(bundle.split("\nProposed tool call:\n", 1)[0])["work"]
    assert work[safety_evidence.OWN_REPOSITORY] == _spelled(body) and list(work)[-1] == safety_evidence.OWN_REPOSITORY


def test_a_project_room_or_an_external_workspace_is_never_ouroboros_own_repository(tmp_path):
    """Whatever the folder is called and whatever it holds (a clone of Ouroboros too): the dispatch's gate calls it
    foreign, and so does the fact."""
    body, room, elsewhere = _folders(tmp_path, "install/repo", "install/projects/ouroboros-clone", "code/ouroboros")
    in_a_room = _work_context(tmp_path, body, project_id="p1",
                              task_metadata={"project_id": "p1", "_project_room_dir": str(room)})
    outside = _work_context(tmp_path, body, workspace_root=elsewhere, workspace_mode="external")

    assert _named(in_a_room) == _spelled(body) and _named(outside) == _spelled(body)


def test_a_bound_candidate_and_the_running_checkout_are_both_ouroboros_own_repository(tmp_path):
    candidate, serving = _folders(tmp_path, "worktrees/copies.noindex/body_work", "install/repo")
    bound = _work_context(tmp_path, candidate, serving_repo_dir=serving)

    assert _named(bound) == _spelled(candidate, serving)


@pytest.mark.parametrize("child, record, named", [
    ({"mode": "acting_subagent", "surface": "self_worktree"}, {"source_is_system_repo": True}, True),
    ({"mode": "acting_subagent", "surface": "self_worktree"}, {"source_is_system_repo": False}, False),
    # A read-only helper of a child that works in a foreign copy inherits the folder and no record of its source.
    ({"mode": "local_readonly_subagent"}, None, False),
])
def test_a_childs_copy_is_named_only_for_an_acting_child_that_copied_the_body(tmp_path, child, record, named):
    """The dispatch's own condition for its protected-path gate: an acting ``self_worktree`` child whose copy the
    host admitted as a copy of the body."""
    body, copy = _folders(tmp_path, "install/repo", "worktrees/copies.noindex/child")
    metadata = {"workspace_copy": {"execution_root": str(copy), **record}} if record else {}
    ctx = _work_context(tmp_path, body, workspace_root=copy, workspace_mode="self_worktree", task_metadata=metadata,
                        task_constraint={**child, "write_root": str(copy)} if "surface" in child else child)

    assert _named(ctx) == _spelled(body, *([copy] if named else []))


def test_naming_the_repository_opens_and_creates_nothing(tmp_path):
    """An acting child whose folder is not resolved yet names the body alone, and the fact makes no folder for it."""
    (body,) = _folders(tmp_path, "install/repo")
    ctx = _work_context(tmp_path, body, project_id="p1", workspace_mode="self_worktree",
                        task_metadata={"project_id": "p1"},
                        task_constraint={"mode": "acting_subagent", "surface": "self_worktree"})
    before = sorted(tmp_path.rglob("*"))

    assert _named(ctx) == _spelled(body) and sorted(tmp_path.rglob("*")) == before


def test_a_repository_behind_a_link_is_named_as_configured_and_as_it_resolves(tmp_path):
    """The host keeps the configured spelling, so a command or a connector may type either one."""
    (real,) = _folders(tmp_path, "volume/Ouroboros/repo")
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "Ouroboros").symlink_to(real.parent, target_is_directory=True)
    configured = tmp_path / "home" / "Ouroboros" / "repo"

    assert _named(_work_context(tmp_path, configured)) == [str(configured), str(real.resolve())]


def test_a_context_without_a_repository_states_no_folder(supervisor):
    """No key rather than an empty or invented folder: an unset or empty value and a test double name nothing."""
    from types import SimpleNamespace
    from unittest import mock

    assert safety_evidence.own_repository(supervisor.ctx) == {}
    assert safety_evidence.own_repository(SimpleNamespace(system_repo_dir="", repo_dir="")) == {}
    assert safety_evidence.own_repository(mock.MagicMock()) == {}
