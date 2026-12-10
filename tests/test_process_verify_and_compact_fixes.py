"""Regression tests for Runtime selection header & un-nested run_script, verify_and_record head+tail
and criterion_source facts, and compact_context keep_last_n 0..20 validation."""
from __future__ import annotations

import json
import sys

import pytest

from ouroboros.tool_result_delivery import compact_verification
from ouroboros.tools.compact_context import _compact_context
from ouroboros.tools.process_facts import _attach_runtime_selection_header, check_output_views
from ouroboros.tools.registry import ToolContext, ToolRegistry


def _registry(tmp_path):
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    reg = ToolRegistry(repo_dir=repo, drive_root=data)
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id="t-bugfixes")
    reg.set_context(ctx)
    return reg, ctx, repo, data


def test_bugfix4_runtime_selection_header_and_unnested_run_script(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    # Empty stub (selected_path is None) is omitted from visible text (still kept in typed facts/meta).
    sample = "exit_code=0 (0.01s)\nSTDOUT:\nhello\n"
    assert _attach_runtime_selection_header(sample, {"selected_path": None, "source": "backend_path"}) == sample

    # Real selected_path renders as one plain-text header line right after exit_code and before STDOUT.
    with_header = _attach_runtime_selection_header(
        sample, {"selected_path": "/usr/bin/python3", "source": "PATH", "version": "3.12"},
    )
    assert with_header.startswith("exit_code=0 (0.01s)\nRuntime selection: /usr/bin/python3 (PATH, 3.12)\nSTDOUT:\nhello\n")
    assert '{"' not in with_header

    # run_script enters process_environment_scope once (never doubly via decorated _run_shell).
    from ouroboros.tools import process_facts

    entries = []
    real_scope = process_facts.process_environment_scope

    def counted_scope(*args, **kwargs):
        entries.append(args[1] if len(args) > 1 else kwargs.get("tool_name"))
        return real_scope(*args, **kwargs)

    monkeypatch.setattr(process_facts, "process_environment_scope", counted_scope)
    reg, _ctx, repo, _data = _registry(tmp_path)
    res = reg.execute_result("run_script", {"script": "print('ok-script')", "interpreter": sys.executable, "cwd": str(repo)})
    assert res.status == "ok" and "ok-script" in res.text
    assert "run_command" not in entries and entries and set(entries) == {"run_script"}
    assert res.text.count("Runtime selection:") == 1
    assert res.text.index("Runtime selection:") < res.text.index("STDOUT:")


def test_bugfix5_verify_head_tail_and_criterion_source(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    reg, ctx, repo, _data = _registry(tmp_path)
    head_marker, middle_marker, tail_marker = "HEAD_SENTINEL_1", "MIDDLE_OMITTED_MARKER", "TAIL_TRACEBACK_99"
    long_output = f"{head_marker}\n" + ("a" * 3_500) + f"\n{middle_marker}\n" + ("b" * 3_500) + f"\n{tail_marker}"
    summary, reply, retention = check_output_views(ctx, long_output, view_cap=4000, summary_cap=20000)
    assert head_marker in reply and tail_marker in reply and middle_marker not in reply
    assert reply.count("…[truncated") == 1 and "output_source" in retention
    assert middle_marker in summary  # under summary_cap -> uncut

    # compact_verification preserves criterion_source alongside status/contract_kind/criterion_id.
    compact = compact_verification({
        "status": "pass", "contract_kind": "explicit_command", "expected_match": "substring",
        "matched": True, "criterion_id": "C2", "criterion_source": "agent_defined", "extra": "drop",
    })
    assert compact == {
        "status": "pass", "contract_kind": "explicit_command", "expected_match": "substring",
        "matched": True, "criterion_id": "C2", "criterion_source": "agent_defined",
    }

    # verify_and_record labels agent_defined checks explicitly on both PASS and FAIL.
    res = reg.execute_result("verify_and_record", {
        "contract_kind": "explicit_command", "cwd": str(repo),
        "check": [sys.executable, "-c", "print('ok')"], "expected": "ok",
    })
    assert "criterion_source=agent_defined (default when undeclared)" in res.text


@pytest.mark.parametrize("bad_value", [-1, 21, True, False, "2"])
def test_bugfix6_compact_context_keep_last_n_validation(tmp_path, bad_value):
    _reg, ctx, _repo, _data = _registry(tmp_path)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "work"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "output 1"},
    ]
    ctx.messages = msgs
    from ouroboros.context_compaction import context_reclaim_transcript_sha256
    ctx._last_context_observation = {"messages": msgs, "revision": context_reclaim_transcript_sha256(msgs)}
    reply = _compact_context(ctx, keep_last_n=bad_value, working_note="Summary of finished stage.")
    assert "keep_last_n is a whole number from 0 to 20" in reply


def test_bugfix6_compact_context_keep_last_n_zero_and_one(tmp_path):
    from ouroboros.context_compaction import context_reclaim_transcript_sha256, context_units, unit_kind

    _reg, ctx, _repo, _data = _registry(tmp_path)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "work"}]
    for i in range(4):
        cid = f"c{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"body {i}"})
    ctx.messages = msgs
    ctx._last_context_observation = {"messages": msgs, "revision": context_reclaim_transcript_sha256(msgs)}
    units = context_units(msgs, scope="dialogue")
    tool_ids = [u.unit_id for u in units if unit_kind(msgs, u) == "tool"]
    assert len(tool_ids) == 4

    # keep_last_n=0 keeps ZERO recent tool units (anchor = len(rows), NOT tool_units[-0]!).
    reply0 = _compact_context(ctx, keep_last_n=0, working_note="All four stages finished.")
    assert "requested" in reply0
    kept0 = set(ctx._pending_compaction["keep_unit_ids"])
    assert not (kept0 & set(tool_ids)), f"keep_last_n=0 must fold all tool units, kept={kept0}"

    # keep_last_n=1 keeps ONLY the single newest tool unit raw (NOT clamped to 2!).
    ctx._pending_compaction = None
    reply1 = _compact_context(ctx, keep_last_n=1, working_note="First three stages finished.")
    assert "requested" in reply1
    kept1 = set(ctx._pending_compaction["keep_unit_ids"])
    assert tool_ids[-1] in kept1
    assert not (kept1 & set(tool_ids[:-1])), f"keep_last_n=1 must not keep older tool units, kept={kept1}"

    # Explicit JSON null (keep_last_n=None) is rejected with TOOL_ARG_ERROR while omission remains valid.
    ctx._pending_compaction = None
    out_null = _compact_context(ctx, working_note="note", keep_last_n=None)
    assert "TOOL_ARG_ERROR" in out_null or "whole number from 0 to 20" in out_null
    assert ctx._pending_compaction is None

    # A note-only call without any selector states plainly that nothing will be folded and names keep_last_n.
    out_note_only = _compact_context(ctx, working_note="Only a note, no selector.")
    assert out_note_only.startswith("Working view requested.") and "no older tool units will be folded" in out_note_only
    assert "keep_last_n=N" in out_note_only


def test_runtime_selection_header_never_splits_verifier_stdout_literal():
    body = (
        "verify_and_record [explicit_command] recorded: exit=0 (no output comparison); root=r, cwd=c; "
        "criterion_source=agent_defined (default when undeclared). Receipt recorded.\n\n"
        "Preamble line from verifier\nSTDOUT:\nreal verifier payload"
    )
    attached = _attach_runtime_selection_header(body, {"selected_path": "/usr/bin/python3", "source": "system"})
    first_line, _, rest = attached.partition("\n")
    assert "Runtime selection: /usr/bin/python3" in first_line
    assert rest == "\nPreamble line from verifier\nSTDOUT:\nreal verifier payload"


def test_verify_and_record_artifact_observation_fail_shows_criterion_source(tmp_path):
    from ouroboros.tools.verify import _verify_and_record

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="t-verify-art")
    res = _verify_and_record(
        ctx,
        contract_kind="artifact_observation",
        artifact_paths=[str(tmp_path / "missing-deliverable.txt")],
    )
    assert "FAIL:" in res
    assert "criterion_source=agent_defined (default when undeclared)" in res
    existing = tmp_path / "deliverable.txt"
    existing.write_text("made", encoding="utf-8")
    observed = _verify_and_record(ctx, contract_kind="artifact_observation", artifact_paths=[str(existing)])
    assert "OBSERVED" in observed and "criterion_source=agent_defined (default when undeclared)" in observed
