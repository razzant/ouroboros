"""v6.60.0 (Phase 4) — answer protocol (contract-gated FINAL ANSWER) and the
bytes_equal verification mode. (The blocking widening of acceptance obligations
retired with the task-acceptance machine.)
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest

from ouroboros.contracts.task_contract import (
    answer_protocol_active,
)


# --- 4.1 contract field ---------------------------------------------------------


def test_answer_protocol_active_gate_reads_ctx_and_dicts():
    from types import SimpleNamespace

    assert answer_protocol_active({"answer_protocol": "final_answer_line"}) is True
    assert answer_protocol_active({"answer_protocol": ""}) is False
    ctx = SimpleNamespace(task_contract={"answer_protocol": "final_answer_line"}, task_metadata={})
    assert answer_protocol_active(ctx) is True
    ctx2 = SimpleNamespace(task_contract={}, task_metadata={"task_contract": {"answer_protocol": "final_answer_line"}})
    assert answer_protocol_active(ctx2) is True
    assert answer_protocol_active(SimpleNamespace(task_contract={}, task_metadata={})) is False


def test_context_injects_protocol_rule_only_when_declared(tmp_path):
    from ouroboros.context import build_runtime_section

    class _Env:
        repo_dir = str(tmp_path)
        drive_root = tmp_path

    task_with = {"id": "t1", "task_contract": {"answer_protocol": "final_answer_line"}}
    task_without = {"id": "t2", "task_contract": {}}
    with_rule = build_runtime_section(_Env(), task_with)
    without_rule = build_runtime_section(_Env(), task_without)
    assert "FINAL ANSWER" in with_rule
    assert "answer_protocol" in with_rule
    assert "FINAL ANSWER" not in without_rule


def test_protocol_facts_state_the_latch_without_marker_instructions():
    """The 10% FINAL ANSWER flush and the pacing marker tail are gone (#1748); under
    the protocol the facts line states whether a FINAL ANSWER line is latched, and
    ordinary tasks get no marker wording at all."""
    from types import SimpleNamespace

    from ouroboros.loop_messages import _final_answer_fact

    plain = SimpleNamespace(task_contract={}, task_metadata={}, _execution_trace={})
    assert _final_answer_fact(plain) == ""
    protocol = SimpleNamespace(task_contract={"answer_protocol": "final_answer_line"}, task_metadata={},
                               _execution_trace={"tool_calls": []})
    assert _final_answer_fact(protocol) == "FINAL ANSWER line latched: none"
    protocol._execution_trace["best_valid_final_answer"] = "42"
    assert _final_answer_fact(protocol) == "FINAL ANSWER line latched: yes, current"


@pytest.mark.parametrize("overtaken, later_line, reported", [
    (True, "", ""), (True, "80", "80"), (False, "", "100"), (False, "80", "100"), (None, "", "100")])
def test_a_program_gets_no_line_of_an_answer_that_newer_words_overtook(overtaken, later_line, reported):
    """The answer goes out for my human to read; its number answered the question as it stood before. A line written since
    is the result, and a trace an older version wrote says nothing about it. An empty text is no answer to compare."""
    import hashlib

    from ouroboros.outcomes import selected_final_answer

    text = "The report.\nFINAL ANSWER: 100"
    gone = {"content_sha256": hashlib.sha256(text.encode()).hexdigest(), **({} if overtaken is None else {"overtaken": overtaken})}
    trace = {"tool_calls": [], "best_valid_final_answer": later_line, "delivery_candidate": gone}
    assert selected_final_answer(text, trace) == reported and selected_final_answer("", trace) == later_line


# --- 4.3 bytes_equal ---------------------------------------------------------------

def _bytes_equal_ctx(tmp_path):
    """A real ToolContext whose active workspace holds the compared files —
    bytes_equal operands are CONFINED (adversarial r1), so the mechanics tests
    run against workspace-resident files like real callers do."""
    from ouroboros.tools.registry import ToolContext

    work = tmp_path / "ws"
    work.mkdir(exist_ok=True)
    drive = tmp_path / "drive"
    drive.mkdir(exist_ok=True)
    return ToolContext(repo_dir=work, drive_root=drive, task_id="t"), work


def test_bytes_equal_compare(tmp_path):
    from ouroboros.tools.verify import _compare_files_bytes_equal

    ctx, work = _bytes_equal_ctx(tmp_path)
    a = work / "a.bin"
    b = work / "b.bin"
    a.write_bytes(b"hello world" * 100)
    b.write_bytes(b"hello world" * 100)
    equal, detail, _ = _compare_files_bytes_equal(ctx, [str(a), str(b)], work, use_executor=False)
    assert equal is True and "==" in detail

    # Introduce a one-byte divergence mid-file; the detail names the offset + hexdump.
    data = bytearray(b"hello world" * 100)
    data[500] = 0x00
    b.write_bytes(bytes(data))
    equal2, detail2, _ = _compare_files_bytes_equal(ctx, [str(a), str(b)], work, use_executor=False)
    assert equal2 is False
    assert "offset 500" in detail2 and "@" in detail2

    # Size mismatch (prefix case).
    b.write_bytes(b"hello world")
    equal3, detail3, _ = _compare_files_bytes_equal(ctx, [str(a), str(b)], work, use_executor=False)
    assert equal3 is False and "sizes" in detail3

    # Missing file is a fail, not an exception.
    equal4, detail4, _ = _compare_files_bytes_equal(ctx, [str(a), str(work / "nope")], work, use_executor=False)
    assert equal4 is None and "not found" in detail4  # no byte verdict

    # Relative paths resolve against the workspace.
    b.write_bytes(a.read_bytes())
    equal5, _, _ = _compare_files_bytes_equal(ctx, ["a.bin", "b.bin"], work, use_executor=False)
    assert equal5 is True


def test_bytes_equal_confines_operands(tmp_path, monkeypatch):
    """Adversarial r1 hard blocker: the comparison is a byte-read oracle (sizes +
    divergence hexdump), so BOTH operands must clear the same confinement every
    other artifact-path surface enforces — no control-plane, no arbitrary host
    files, no protected black-box references, no absolute/traversal paths in-executor.
    The user_files root is JAILED into the workspace so the refusals are
    deterministic on every OS (Windows runners put pytest tmp INSIDE the user
    home, where the deliberate user_files lane would otherwise admit tmp siblings)."""
    from ouroboros.tools.verify import _compare_files_bytes_equal

    ctx, work = _bytes_equal_ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(work))
    inside = work / "golden.bin"
    inside.write_bytes(b"data")

    # Arbitrary host file (outside workspace + home): refused, no size/hexdump leak.
    equal, detail, _ = _compare_files_bytes_equal(
        ctx, ["/etc/passwd", str(inside)], work, use_executor=False
    )
    assert equal is None and "refused" in detail
    assert "sizes" not in detail and "@" not in detail

    # Control-plane (the data drive) is refused even though it exists on disk.
    secret = pathlib.Path(ctx.drive_root) / "settings.json"
    secret.write_text("{}", encoding="utf-8")
    equal2, detail2, _ = _compare_files_bytes_equal(
        ctx, [str(secret), str(inside)], work, use_executor=False
    )
    assert equal2 is None and "refused" in detail2

    # Relative traversal out of the workspace: refused.
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"data")
    equal3, detail3, _ = _compare_files_bytes_equal(
        ctx, ["../outside.bin", str(inside)], work, use_executor=False
    )
    assert equal3 is None and "refused" in detail3

    # Executor surface: absolute and traversing operands are refused BEFORE any cmp
    # runs (same rule as _probe_artifact_lifecycle — no hidden-grader oracle).
    equal4, detail4, _ = _compare_files_bytes_equal(
        ctx, ["/hidden/tests/expected.bin", "golden.bin"], work, use_executor=True
    )
    assert equal4 is None and "workspace-relative" in detail4
    equal5, detail5, _ = _compare_files_bytes_equal(
        ctx, ["golden.bin", "../peer/graded.bin"], work, use_executor=True
    )
    assert equal5 is None and "workspace-relative" in detail5


def test_bytes_equal_user_files_lane_is_deliberate(tmp_path, monkeypatch):
    """Claudexor final-review adjudication pinned as a contract: an in-home file
    that clears the user_files guard IS a valid bytes_equal operand (the agent's
    profiles already grant full user_files READ — a size/hexdump is weaker), while
    a bench-style OUROBOROS_USER_FILES_ROOT jail confines the lane: the same
    outside-jail path refuses."""
    from ouroboros.tools.verify import _compare_files_bytes_equal

    ctx, work = _bytes_equal_ctx(tmp_path)
    inside = work / "golden.bin"
    inside.write_bytes(b"data")
    # Simulate "in-home, non-secret" by pointing the user_files root at tmp_path:
    # the sibling file clears the guard → comparable (deliberate lane).
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    owner_file = tmp_path / "owner_notes.bin"
    owner_file.write_bytes(b"data")
    equal, detail, _ = _compare_files_bytes_equal(
        ctx, [str(owner_file), str(inside)], work, use_executor=False
    )
    assert equal is True and "refused" not in detail
    # Jail the user_files root elsewhere: the SAME operand now refuses (bench shape).
    jail = tmp_path / "jail"
    jail.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    equal2, detail2, _ = _compare_files_bytes_equal(
        ctx, [str(owner_file), str(inside)], work, use_executor=False
    )
    assert equal2 is None and "refused" in detail2


def test_bytes_equal_refuses_protected_black_box_reference(tmp_path):
    """A black-box reference binary must stay byte-opaque: comparing it IS reading
    its bytes, so the protected-artifacts read_bytes denial applies."""
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.verify import _compare_files_bytes_equal

    work = tmp_path / "ws"
    work.mkdir()
    drive = tmp_path / "drive"
    drive.mkdir()
    ref = work / "reference_bin"
    ref.write_bytes(b"opaque")
    probe = work / "probe.bin"
    probe.write_bytes(b"opaque")
    record = {"id": "ref", "role": "black_box_reference", "paths": ["./reference_bin"]}
    ctx = ToolContext(
        repo_dir=work, drive_root=drive, task_id="t",
        task_metadata={"task_contract": {"resource_policy": {"protected_artifacts": [record]}}},
    )
    equal, detail, _ = _compare_files_bytes_equal(
        ctx, [str(ref), str(probe)], work, use_executor=False
    )
    assert equal is None and "refused" in detail


def test_review_output_budget_knob_lowers_never_raises(monkeypatch):
    """OUROBOROS_REVIEW_MAX_TOKENS lets an operator shrink the reviewer response
    reservation so a mega-diff input pack + output fits a reviewer endpoint's
    context cap (triad r3: 999K input + 65K default output overflowed ALL triad
    endpoints). Floored at 8192; can never exceed the 65536 default."""
    from ouroboros.tools.review import _review_output_budget

    monkeypatch.delenv("OUROBOROS_REVIEW_MAX_TOKENS", raising=False)
    assert _review_output_budget() == 65536
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_TOKENS", "32768")
    assert _review_output_budget() == 32768
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_TOKENS", "128")
    assert _review_output_budget() == 8192
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_TOKENS", "999999")
    assert _review_output_budget() == 65536
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_TOKENS", "bogus")
    assert _review_output_budget() == 65536


def test_bytes_equal_executor_infra_exit_is_not_a_byte_verdict(tmp_path, monkeypatch):
    """cmp exit >1 (missing binary =127, missing file =2) is an INFRA failure —
    still FAIL, but the receipt must not claim the bytes differ (triad r3)."""
    import ouroboros.workspace_executor as wx
    from ouroboros.tools.verify import _compare_files_bytes_equal

    ctx, work = _bytes_equal_ctx(tmp_path)
    (work / "a.bin").write_bytes(b"x")
    (work / "b.bin").write_bytes(b"x")
    monkeypatch.setattr(
        wx, "execute",
        lambda *a, **k: wx.ExecutorResult(127, stderr="cmp: not found", operation_outcome="completed"),
    )
    equal, detail, _ = _compare_files_bytes_equal(ctx, ["a.bin", "b.bin"], work, use_executor=True)
    assert equal is None  # still a FAIL; no byte verdict either way
    assert "infra error" in detail and "bytes differ" not in detail


@pytest.mark.parametrize("cmp_exit, cause, detail", [
    (None, "timeout", "did not finish within 60s"),
    (None, "not_started", "was not started"),
    (0, "unconfirmed", "completion was not confirmed"),
    (1, "unconfirmed", "completion was not confirmed"),
], ids=["cmp-timed-out", "cmp-not-started", "unknown-backend-cli-zero", "unknown-backend-cli-one"])
def test_bytes_equal_executor_cmp_without_a_verdict_keeps_the_checks_own_receipt(tmp_path, monkeypatch, cmp_exit, cause, detail):
    """A primary exit 0 is real; failure to establish a byte verdict is a separate fact."""
    import ouroboros.workspace_executor as wx
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools import shell
    from ouroboros.tools.verify import _verify_and_record

    ctx, work = _bytes_equal_ctx(tmp_path)
    (work / "a.bin").write_bytes(b"x")
    (work / "b.bin").write_bytes(b"x")
    comparisons = []

    def execute(_ctx, cmd, _cwd, timeout, **_kwargs):
        if cmd[0] != "cmp":  # the check itself, then the artifact lifecycle probe
            return wx.ExecutorResult(0, operation_outcome="completed")
        comparisons.append((cmd, timeout))
        if cause == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if cmp_exit is not None:
            return wx.ExecutorResult(cmp_exit, stderr="private diagnostic", operation_outcome="unknown")
        refused = OSError(2, "private diagnostic", "docker")
        refused.process_not_started = True  # as the executor's Popen marks a start that failed
        raise refused

    monkeypatch.setattr(shell, "_executor_can_run_cwd", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(wx, "execute", execute)
    text = str(_verify_and_record(ctx, contract_kind="explicit_command", check=["true"],
                                  expected_match="bytes_equal", artifact_paths=["a.bin", "b.bin"]))
    row, = read_verification_receipts(ctx.drive_root, "t")
    assert (row["status"], row["returncode"], row["matched"]) == ("fail", 0, None) and "timed_out" not in row
    assert row["comparison_cause"] == cause and detail in row["comparison_detail"] and detail in text
    assert "FAIL: exit=0" in text and "bytes differ" not in text and "private diagnostic" not in text
    assert "a.bin" not in row["comparison_detail"] and "b.bin" not in row["comparison_detail"]
    assert comparisons == [(["cmp", "--", "a.bin", "b.bin"], 60)]


@pytest.mark.parametrize("kind", ["stop-now", "admission-closed", "pause", "store", "unknown"])
def test_bytes_equal_executor_cmp_never_turns_stop_pause_or_store_into_a_comparison_fail(tmp_path, monkeypatch, kind):
    """Stop now, Stop or Panic closing admission (which carries ``process_not_started``), Pause, the store and an
    unknown error propagate from the comparison to their own handling; none becomes a FAIL without a verdict."""
    import ouroboros.workspace_executor as wx
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.store import StoreError
    from ouroboros.tools.shell_process import CommandAdmissionClosed, CommandStopped
    from ouroboros.tools.verify import _compare_files_bytes_equal

    ctx, work = _bytes_equal_ctx(tmp_path)
    (work / "a.bin").write_bytes(b"x")
    (work / "b.bin").write_bytes(b"x")
    error = {"stop-now": CommandStopped(["cmp"], "", "", exit_observed=True),
             "admission-closed": CommandAdmissionClosed("Stop retired command admission before the gate opened"),
             "pause": OwnerPauseRefused("Pause holds new launches", held=True),
             "store": StoreError("the store cannot serve"), "unknown": RuntimeError("unexpected")}[kind]
    if kind in ("pause", "store"):
        error.process_not_started = True  # even marked, Pause and the store are not a start refusal

    def execute(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(wx, "execute", execute)
    with pytest.raises(type(error)) as raised:
        _compare_files_bytes_equal(ctx, ["a.bin", "b.bin"], work, use_executor=True)
    assert raised.value is error


def test_bytes_equal_rejected_for_non_run_kinds(tmp_path):
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.verify import _verify_and_record

    work = tmp_path / "ws"
    work.mkdir()
    drive = tmp_path / "drive"
    drive.mkdir()
    ctx = ToolContext(repo_dir=work, drive_root=drive, task_id="t")
    out = _verify_and_record(
        ctx, contract_kind="artifact_observation",
        expected_match="bytes_equal", artifact_paths=["a.bin", "b.bin"],
    )
    assert "TOOL_ARG_ERROR" in out and "run-kind" in out


def test_verify_and_record_bytes_equal_requires_two_paths(tmp_path):
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.verify import _verify_and_record

    work = tmp_path / "ws"
    work.mkdir()
    drive = tmp_path / "drive"
    drive.mkdir()
    ctx = ToolContext(repo_dir=work, drive_root=drive, task_id="t")
    out = _verify_and_record(
        ctx, contract_kind="explicit_command", check=["true"],
        expected_match="bytes_equal", artifact_paths=["only-one.txt"],
    )
    assert "TOOL_ARG_ERROR" in out and "exactly two files" in out
