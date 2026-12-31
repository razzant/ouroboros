"""The deep self-review's reviewer row (Ф3 R6/R7; PR-3 decision 3A).

Deep self-review runs on ONE reviewer row of the shared vocabulary: the direct
Main row when nothing names another (the retired ``deep_review`` lane row and
``OUROBOROS_MODEL_DEEP_SELF_REVIEW`` key reach it only through the migration), or
the row a caller hands in (``review_change(subject=system)`` naming a catalog
row). Delivery is retrieval either way — an api row is the bounded native
inspection episode, a session row a delegated run.
"""

import json
import math
import ntpath
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("provider_catalog_offline")

# The row identity the retired lane minted for its singleton; the executions
# below are keyed by the row they ran on, so any fixed id serves the tests.
_DEEP_SLOT_ID = "deep_review_slot_1"

_ROSTER = {
    "enabled": True,
    "items": [
        {"subagent_id": "api-critic", "name": "API critic", "recommended_use": "x",
         "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-terra"}, "effort": "medium"},
        {"subagent_id": "session-critic", "name": "Session critic", "recommended_use": "y",
         "route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol",
                   "credential_profile_id": "profile-1"}, "effort": "high"},
    ],
}


@pytest.fixture()
def env(monkeypatch):
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps(_ROSTER))
    for key in ("OUROBOROS_REVIEW_MODELS", "OUROBOROS_MODEL_DEEP_SELF_REVIEW", "OUROBOROS_EFFORT_DEEP_SELF_REVIEW"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# The two deliveries of ``run_deep_self_review`` on the row.
# ---------------------------------------------------------------------------

import copy  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from unittest import mock  # noqa: E402

from ouroboros import deep_self_review  # noqa: E402
from ouroboros.deep_self_review import (  # noqa: E402
    _REPORT_CONTRACT,
    deep_review_route,
    run_deep_self_review,
)
from ouroboros.review_execution import ReviewAttemptResult, ReviewRouteKind, ReviewRouteUnavailable  # noqa: E402
from ouroboros.reviewer_slot_config import ConfiguredReviewerSlot, reviewer_slot_last_executions  # noqa: E402
from tests._review_session_route_shared import FakeLLM, _terminal_detail  # noqa: E402
from tests._review_session_route_shared import fake_route as __fake_route  # noqa: E402
from tests._review_substrate_shared import user_text as _user_text  # noqa: E402

fake_route = __fake_route


class _ScriptedLLM:
    """chat() replays a script; captures every messages payload it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs.get("messages"))})
        if not self.script:
            raise AssertionError("script exhausted — the executor made an extra call")
        return self.script.pop(0), {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0}


def _tool_call(name, args, call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


_BIBLE = "# BIBLE\n\n## Principle 0: Agency\n\nOuroboros is a becoming personality.\n" * 3
_REPORT = "Read: BIBLE.md in full; memory inline.\n\n# Deep self-review\n\nCRITICAL: loop.py finalization race.\n"


@pytest.fixture()
def review_repo(tmp_path, monkeypatch):
    from ouroboros.tools import review_helpers

    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "BIBLE.md").write_text(_BIBLE, encoding="utf-8")
    (repo / "docs" / "ARCHITECTURE.md").write_text("# Arch\n\n## Review stack\n\ntext\n\n#### Deep self-review\n\nmore\n", encoding="utf-8")
    (repo / "docs" / "DEVELOPMENT.md").write_text("# Dev\n\n## Rules\n\nx\n", encoding="utf-8")
    (repo / "docs" / "CHECKLISTS.md").write_text("# Checks\n\n## Change Review Checklist\n\ny\n", encoding="utf-8")
    (repo / "ouroboros").mkdir()
    (repo / "ouroboros" / "loop.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr(review_helpers, "REPO_ROOT", repo)
    return repo


@pytest.fixture()
def review_drive(tmp_path):
    drive = tmp_path / "drive"
    (drive / "memory" / "knowledge").mkdir(parents=True)
    (drive / "memory" / "identity.md").write_text("I am Ouroboros.\n", encoding="utf-8")
    (drive / "memory" / "scratchpad.md").write_text("Working notes.\n", encoding="utf-8")
    (drive / "memory" / "knowledge" / "overview.md").write_text("## Overview\n- what holds now\n", encoding="utf-8")
    (drive / "state").mkdir()
    (drive / "logs").mkdir()
    return drive


def _row(kind="api_chat", target="openai/fake-deep", **fields):
    return ConfiguredReviewerSlot(slot_id=_DEEP_SLOT_ID, kind=kind, target_id=target, **fields)


def _native_row():
    return _row(subagent_id="api-critic")


def _session_row():
    return _row("agent_session", "codex=gpt-5.6-sol", session_target="codex=gpt-5.6-sol", profile_id="lagoon")


def test_native_row_runs_the_inspection_episode_over_repo_and_memory(review_repo, review_drive, monkeypatch):
    """A configured-subagent api row is a NATIVE episode through the shared
    executor seam: the task carries the role prompt, the memory whitelist
    inline byte-exact, BIBLE.md delivered inline and the governance
    navigation maps; the data plane is the REAL runtime root; the report
    comes back behind the host header with host-observed coverage."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "BIBLE.md"}, "c1")]},
        {"tool_calls": [_tool_call("read_file", {"path": "memory/identity.md", "root": "runtime_data"}, "c2")]},
        {"content": _REPORT},
    ])
    progress = []
    text, usage = run_deep_self_review(review_repo, review_drive, llm, progress.append,
                                       task_id="dsr-1", slot=_native_row())
    header, body = text.split("\n\n", 1)
    assert body == _REPORT
    assert header.startswith(
        "<!-- deep-review provenance: delivery=native_tool_rounds, model=openai/fake-deep, memory=3/6, "
        "memory_missing=registry.md,WORLD.md,index-full.md, "
        "coverage=BIBLE.md:delivered_inline, incomplete=none, attestation=host_observed, rounds=3, tool_calls=2, receipts=2, "
        "end_reason=final_answer, coverage_basis=source_ranges, serialized_chars_diagnostic=")
    assert "previous_prompt_tokens=10" in header
    assert "output_allowance_tokens=" in header and "transcript=" not in header and "landing=" not in header
    assert "_Deep self-review: native inspection episode on openai/fake-deep — 3 rounds, 2 tool calls" in header
    assert "BIBLE.md delivered inline in full; memory 3/6 inlined (omitted: registry.md missing, WORLD.md missing, index-full.md missing); complete_" in header
    assert usage["deep_review_memory"]["inlined"] == 3 and usage["deep_review_memory"]["dispositions"]["memory/WORLD.md"] == "missing"
    assert usage["native_rounds"] == 3 and usage["host_file_read_attestation"] == "host_observed"
    assert usage["resolved_model"] == "openai/fake-deep" and "execution_status" not in usage
    assert not [d for d in usage.get("capability_delta", []) if str(d.get("reason", "")).startswith("deep_review_")]
    # The episode task: role prompt + method, memory inline byte-exact, BIBLE
    # inline in full, nav maps, and the REPORT contract (never the
    # JSON array the executors fall back to).
    first = llm.calls[0]["messages"]
    task = _user_text(next(m["content"] for m in first if m["role"] == "user"))
    assert "deep self-review of the Ouroboros project" in task
    assert "delivered IN FULL below" in task and f"{len(_BIBLE):,} chars" in task
    assert task.count(_BIBLE) == 1
    assert "## FILE: drive/memory/identity.md\nI am Ouroboros.\n" in task
    assert "## FILE: drive/memory/knowledge/overview.md\n## Overview\n- what holds now\n" in task
    assert "drive/memory/knowledge/patterns.md" not in task and "improvement-backlog.md" not in task
    assert "Memory dispositions (6 whitelisted): memory/identity.md inlined; memory/scratchpad.md inlined; memory/registry.md missing" in task
    assert "ARCHITECTURE.md (navigation map)" in task and "Deep self-review" in task
    assert "Deliver the report itself as plain markdown prose" in task
    assert "Begin with one line naming what you read" in task
    assert "JSON array" not in task
    # The REAL data root is the episode's data plane (R5): memory is readable.
    tool_msgs = [m for m in llm.calls[2]["messages"] if m.get("role") == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "c1" and "becoming personality" in tool_msgs[0]["content"]
    assert tool_msgs[1]["tool_call_id"] == "c2" and "I am Ouroboros." in tool_msgs[1]["content"]
    # «Выполняется как» for the deep-review row, and the progress names the delivery.
    last = reviewer_slot_last_executions()[_DEEP_SLOT_ID]
    assert last["surface"] == "deep_self_review" and last["status"] == "responded"
    # The scripted replies name no model: what answered stays unknown, never the row's own label.
    assert last["requested"]["subagent_id"] == "api-critic" and last["effective"]["model"] == ""
    assert any("native_tool_rounds" in line for line in progress)


def test_native_row_needs_no_second_read_of_inline_bible(review_repo, review_drive, monkeypatch):
    """Inline delivery satisfies the exact constitution source without a tool read.
    The older line-only receipt fold remains explicit below."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "ouroboros/loop.py"}, "c1")]},
        {"content": _REPORT},
    ])
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row())
    assert text.endswith(_REPORT)
    assert "coverage=BIBLE.md:delivered_inline" in text and "BIBLE.md delivered inline in full; memory 3/6 inlined" in text
    assert text.split("\n")[1].endswith("; complete_")
    assert not [d for d in usage.get("capability_delta", []) if d["reason"].startswith("deep_review_")]
    assert reviewer_slot_last_executions()[_DEEP_SLOT_ID]["status"] == "responded"

    def cov(receipts, calls=None):
        return deep_self_review._native_read_coverage(
            {"native_tool_calls": len(receipts) if calls is None else calls, "native_tool_receipts": receipts}, review_repo)["BIBLE.md"]

    def rec(path, start, end, total, root="", outcome="executed", opened=None):
        # Shaped like a real receipt: `opened_path` is what the reader opened
        # (the raw `path` is the model's spelling; a receipt that rendered
        # nothing has no opened path).
        return {"tool": "read_file", "path": path, "root": root, "outcome": outcome,
                "start_line": start, "end_line": end, "total_lines": total,
                "opened_path": path if opened is None else opened}

    # Full coverage only when the merged intervals cover the whole file.
    assert cov([rec("BIBLE.md", 1, 12, 12)])["state"] == "read"
    two = cov([rec("BIBLE.md", 1, 6, 12), rec("BIBLE.md", 7, 12, 12)])
    assert two["state"] == "read" and two["covered_lines"] == 12
    one = cov([rec("BIBLE.md", 1, 1, 12)])
    assert one["state"] == "partial" and one["fraction"] == round(1 / 12, 3)
    overlap = cov([rec("BIBLE.md", 1, 6, 12), rec("BIBLE.md", 1, 6, 12), rec("BIBLE.md", 3, 8, 12)])
    assert overlap["state"] == "partial" and overlap["covered_lines"] == 8
    # Coverage folds on the OPENED path, never on the model's spelling: every
    # spelling the REAL registry reads as BIBLE.md (absolute in-repo, whitespace-
    # padded, redundant `repo/` prefix, dot-prefixed) credits
    # `read` — one scripted episode per spelling, through the real registry.
    total = len(_BIBLE.splitlines())
    for spelled in (str(review_repo / "BIBLE.md"), " BIBLE.md", "repo/BIBLE.md", "./BIBLE.md", "BIBLE.md"):
        llm = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": spelled}, "c1")]}, {"content": _REPORT}])
        text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row())
        receipt = usage["native_tool_receipts"][0]
        assert (receipt["path"], receipt["opened_path"], receipt["eof"], receipt["total_lines"]) == (spelled, "BIBLE.md", True, total), receipt
        assert "coverage=BIBLE.md:delivered_inline" in text and "BIBLE.md delivered inline in full" in text, (spelled, text.split("\n")[0])
        assert not [d for d in usage.get("capability_delta", []) if d["reason"].startswith("deep_review_")]
    # ...and on the OPENED root: a padded root spelling the registry reads as a
    # repository root credits `read` (the raw `root` stays the model's spelling).
    for root in (" system_repo ", "active_workspace ", "system_repo"):
        llm = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": "BIBLE.md", "root": root}, "c1")]}, {"content": _REPORT}])
        text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row())
        receipt = usage["native_tool_receipts"][0]
        assert (receipt["root"], receipt["opened_root"], receipt["opened_path"], receipt["eof"]) == (root, root.strip(), "BIBLE.md", True), receipt
        assert "coverage=BIBLE.md:delivered_inline" in text, (root, text.split("\n")[0])
        assert not [d for d in usage.get("capability_delta", []) if d["reason"].startswith("deep_review_")]
    # A receipt without an opened path is matched by its raw spelling, where a
    # `..` component names nothing (refused before dispatch, nothing rendered).
    assert cov([{"tool": "read_file", "path": "a/../BIBLE.md", "root": "", "outcome": "executed"}])["state"] == "missing"
    # A data-plane read of a same-named file is NOT the repository read.
    assert cov([rec("BIBLE.md", 1, 12, 12, root="runtime_data")])["state"] == "missing"
    # Refused / withheld reads are not reads; capped receipts or a receipt
    # without an extent make absence `unobserved`, never `missing`.
    assert cov([rec("BIBLE.md", 1, 12, 12, outcome="withheld")])["state"] == "missing"
    assert cov([rec("ouroboros/loop.py", 1, 2, 2)], calls=5)["state"] == "unobserved"
    assert cov([{"tool": "read_file", "path": "BIBLE.md", "root": "", "outcome": "executed"}])["state"] == "unobserved"
    assert cov([rec("BIBLE.md", 1, 6, 12)], calls=3)["state"] == "unobserved"  # partial AND capped: the tail may hold the rest
    # One measured receipt beside one extent-less receipt: the unmeasured one may
    # hold the rest — `unobserved`, never `partial` (full coverage must be PROVEN).
    assert cov([rec("BIBLE.md", 1, 6, 12), {"tool": "read_file", "path": "BIBLE.md", "root": "", "outcome": "executed"}])["state"] == "unobserved"
    assert cov([rec("BIBLE.md", 1, 12, 12), {"tool": "read_file", "path": "BIBLE.md", "root": "", "outcome": "executed"}])["state"] == "read"
    # A measured EMPTY delivery (cursor past the window, start past EOF) delivered
    # nothing of the file: `missing`, never an inverted claim.
    assert cov([rec("BIBLE.md", 13, 12, 12)])["state"] == "missing"
    assert cov([rec("BIBLE.md", 13, 12, 12), rec("BIBLE.md", 1, 3, 12)])["state"] == "partial"


def test_native_row_continues_past_retired_cap_to_final_report(review_repo, review_drive, monkeypatch):
    """Serialized growth never replaces the reviewer's final report with its draft."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OUROBOROS_REVIEW_NATIVE_MAX_TRANSCRIPT_CHARS", "50000")
    (review_repo / "big.txt").write_text("x" * 60_000, encoding="utf-8")
    draft = "# Deep self-review (draft)\n\nCRITICAL: loop.py finalization race.\n"
    script = [{"content": draft, "tool_calls": [_tool_call("read_file", {"path": "big.txt"}, "c1")]},
              {"content": _REPORT}]
    llm = _ScriptedLLM(script)
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row())
    assert text.endswith("\n\n" + _REPORT)
    assert "incomplete=none" in text and "INCOMPLETE" not in text
    assert usage["native_transcript_chars"] > 50_000
    assert usage["native_end_reason"] == "final_answer" and not usage.get("native_incomplete")
    assert "execution_status" not in usage and len(llm.calls) == 2
    assert "x" * 60_000 in next(m["content"] for m in llm.calls[1]["messages"] if m.get("role") == "tool")


class _FakeSessionExecutor:
    """Stands in for the session executor at the ONE transport seam."""

    instances: list = []

    def __init__(self, assignment, *, llm=None):
        self.assignment = assignment
        self.llm = llm
        type(self).instances.append(self)

    def prompt_payload(self):
        return {"session_prompt": "p"}

    def failure_custody(self):
        return {"delegated_run_started": False, "delegated_run_id": "", "pending_invocation_id": ""}

    def execute(self):
        return ReviewAttemptResult(
            message={"content": _REPORT, "session_transcript": _REPORT, "delegated_run_id": "run-1", "verdict_method": "report"},
            usage={"provider": "claudexor", "resolved_model": "gpt-5.6-sol", "delegated_route": "codex",
                   "delegated_run_id": "run-1", "verdict_method": "report", "cost_disclosed_usd": 0.4},
            raw_text=_REPORT,
        )


def test_a_split_root_system_review_books_its_session_in_the_canonical_root(
    tmp_path, review_repo, review_drive, monkeypatch, fake_route,
):
    """A system review reads the fork's memory but charges the same ledger that admits its parent."""
    from ouroboros import claudexor_daemon, review_checking, review_execution
    from ouroboros.usage_accounting import usage_projection

    parent, child = tmp_path / "parent-data", review_drive
    (parent / "state").mkdir(parents=True)
    (parent / "logs").mkdir()
    checking_roots = []
    real_wave_checking_source = review_checking.wave_checking_source

    def capture_checking(session_root, slots, *, data_root, **kwargs):
        checking_roots.append(data_root)
        return real_wave_checking_source(session_root, slots, data_root=data_root, **kwargs)

    monkeypatch.setattr(review_checking, "wave_checking_source", capture_checking)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: fake_route())
    monkeypatch.setattr(review_execution, "session_route_for_review_slot", lambda _slot: review_execution.review_session_route())
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    fake_route.detail = _terminal_detail(_REPORT)
    fake_route.detail["summary"]["spendUsd"] = 0.4
    ctx = SimpleNamespace(drive_root=str(child), budget_drive_root=str(parent), task_id="split-task",
                          root_task_id="split-task", task_metadata={})
    text, usage = deep_self_review.run_deep_self_review(
        review_repo, child, FakeLLM(), lambda _message: None,
        task_id="split-task", slot=_session_row(), usage_ctx=ctx)

    assert text.endswith(_REPORT), text
    assert checking_roots == [parent.resolve()]
    [body] = [body for gateway in fake_route.instances for body in gateway.start_requests]
    assert "## FILE: drive/memory/identity.md\nI am Ouroboros.\n" in body["prompt"]
    assert usage["cost_disclosed_usd"] == 0.4 and usage["settlement"]["ledger_recorded"] is True
    assert usage_projection(parent, global_limit_usd=1.0)["remaining_known_usd"] == pytest.approx(0.6)
    assert usage_projection(child, global_limit_usd=1.0)["remaining_known_usd"] == pytest.approx(1.0)


def test_session_row_runs_through_the_session_executor_with_the_report_contract(review_repo, review_drive, monkeypatch):
    """An agent_session row: the same hand-built request rides the seam, the
    report contract and the real data root travel in the policy, the slot
    carries the row's target/pin and an explicit logical window narrowed by
    the owner deadline, and tool reading stays distinct from observed inline delivery."""
    import ouroboros.review_execution as review_execution

    _FakeSessionExecutor.instances = []
    monkeypatch.setattr(review_execution, "_review_route_executor", _FakeSessionExecutor)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    deadline = (datetime.now(timezone.utc) + timedelta(seconds=600)).isoformat()
    before = time.monotonic()
    text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None,
                                       task_id="dsr-2", deadline_at=deadline, slot=_session_row())
    assert text.endswith(_REPORT)
    assert text.startswith(
        "<!-- deep-review provenance: delivery=agent_session, model=gpt-5.6-sol, memory=3/6, "
        "memory_missing=registry.md,WORLD.md,index-full.md, "
        "coverage=BIBLE.md:delivered_inline, incomplete=unobserved, attestation=unobserved, "
        f"generated_at={usage['deep_review_generated_at']}, source_revision=unknown -->\n"
        "_Deep self-review: agent session codex=gpt-5.6-sol (model gpt-5.6-sol) — tool reads not host-observed; "
        "BIBLE.md delivered inline in full; memory 3/6 inlined (omitted: registry.md missing, WORLD.md missing, index-full.md missing); "
        "completeness not host-observed_\n"
        f"Report generated at {usage['deep_review_generated_at']}; reviewed source revision: unknown (not captured).\n\n")
    # A session carries NO round/receipt facts — by construction, not by key absence.
    comment = text.split("\n", 1)[0]
    assert "rounds=" not in comment and "receipts=" not in comment and "tool_calls=" not in comment
    executor = _FakeSessionExecutor.instances[0]
    request, slot = executor.assignment.request, executor.assignment.slot
    assert request.surface == "deep_self_review" and request.session_root == str(review_repo)
    assert request.policy["output_contract"] is _REPORT_CONTRACT
    assert request.policy["native_data_root"] == str(review_drive)
    assert request.max_tokens == 100_000 and request.no_proxy is True and request.deadline_at == deadline
    assert "## FILE: drive/memory/identity.md\nI am Ouroboros.\n" in request.session_task
    assert slot.route is ReviewRouteKind.AGENT_SESSION and slot.session_target == "codex=gpt-5.6-sol"
    assert slot.session_profile == "lagoon" and slot.slot_id == _DEEP_SLOT_ID
    assert slot.max_tokens == 100_000 and slot.role_hint == "deep self-reviewer"
    # The logical window: the task ceiling narrowed by the owner deadline (never the 300 s default).
    assert 0 < slot.timeout_sec < 600
    assert before < executor._logical_deadline_monotonic < before + 600
    assert executor.assignment.custody_root == review_drive and executor.assignment.call_type == "deep_self_review"
    last = reviewer_slot_last_executions()[_DEEP_SLOT_ID]
    # The engine accepted run-1, so the send was witnessed; the model is the one the session resolved.
    assert last["effective"] == {"route": "agent_session:codex", "physical_dispatch_observed": True,
                                 "model": "gpt-5.6-sol", "verdict_method": "report"}
    assert last["requested"]["session_target"] == "codex=gpt-5.6-sol" and last["requested"]["profile_id"] == "lagoon"
    # Without an owner deadline the window is the task's finite lifetime; with none either,
    # there is no window (retired pin: the 6 h operation fallback), never a socket timeout.
    monkeypatch.delenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", raising=False)
    for lifetime, expected in (("3600", 3600.0), ("unlimited", None)):
        monkeypatch.setenv("OUROBOROS_TASK_ABS_CEILING_SEC", lifetime)
        _FakeSessionExecutor.instances = []
        run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
        executor = _FakeSessionExecutor.instances[0]
        assert executor.assignment.slot.timeout_sec == expected
        assert (executor._logical_deadline_monotonic is None) == (expected is None)


def test_a_session_starts_failed_preparation_is_said_by_its_report_and_its_failure(review_repo, review_drive, monkeypatch):
    """#5353: the session start could not prepare its scratch (DELEGATED_ADMISSION §2), as its receipts'
    ``review_source_delivery`` says. The report's provenance keeps the bare code in its comment and says the gap on
    its human line after completeness; a session that then fails says it in its record and behind Details, never in
    the phrase, and the record its notice row repeats stays the returned text, the ledger record named too."""
    import ouroboros.review_execution as review_execution
    from ouroboros.helper_receipt import service_gaps

    delivery = {"strict_model": {"requested": True, "submitted": True, "reason": ""}, "service_gap": "scratch_unavailable"}

    class _Unprepared(_FakeSessionExecutor):
        def failure_custody(self):
            return {**super().failure_custody(), "review_source_delivery": dict(delivery)}

        def execute(self):
            result = super().execute()
            return ReviewAttemptResult(message=result.message, raw_text=result.raw_text,
                                       usage={**result.usage, "review_source_delivery": dict(delivery)})

    class _Lost(_Unprepared):
        def execute(self):
            raise RuntimeError("socket reset")

    [said] = service_gaps("scratch_unavailable")
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    monkeypatch.setattr(review_execution, "_review_route_executor", _Unprepared)
    text, _usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
    comment, human = text.split("\n")[:2]
    assert "service_gap=scratch_unavailable" in comment.removesuffix(" -->").split(", "), comment
    assert said in human, human
    assert text.endswith(_REPORT) and "strict_model" not in text

    monkeypatch.setattr(review_execution, "_review_route_executor", _Lost)
    text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
    row = usage["host_notice_row"]
    assert text == row["record"]
    assert row["text"].strip() and said not in row["text"]
    for detail in (row["record"], row["notice"]["details"]):
        assert "RuntimeError" in detail and "socket reset" in detail and said in detail
    assert deep_self_review.with_review_record(text, usage, "rl-1") == row["record"] and "rl-1" in row["notice"]["details"]


@pytest.mark.parametrize("opened,elapsed,window,expected", [
    (124.00000000000013, 5.25, 900.0, 895),
    (1024.0, 0.0, math.nextafter(900, math.inf), 901),
    pytest.param(124.0, 29.5, 30.0, 1, id="half-second-before-expiry"),
    pytest.param(124.0, 30.0, 30.0, 0, id="elapsed-exactly-at-expiry"),
    (124.0, 0.0, None, None),
])
def test_deep_session_first_wire_uses_the_clock_that_opened_its_window(
    review_repo, review_drive, monkeypatch, fake_route, opened, elapsed, window, expected,
):
    from ouroboros import claudexor_daemon, review_execution

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: fake_route())
    monkeypatch.setattr(review_execution, "session_route_for_review_slot", lambda _slot: review_execution.review_session_route())
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda _row: "")
    monkeypatch.setattr("ouroboros.deadline_utils.review_operation_timeout_sec", lambda *_a, **_kw: window)
    clock = [opened]
    monkeypatch.setattr(deep_self_review, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    # The execution clock has a prior excluded quota wait; it is not the raw
    # clock deep_self_review used when it opened this window.
    monkeypatch.setattr(review_execution, "monotonic_now", lambda: clock[0] - 17.0)
    original = review_execution.AgentSessionReviewExecutor._run_session

    def run_session(executor):
        clock[0] = opened + elapsed
        return original(executor)

    monkeypatch.setattr(review_execution.AgentSessionReviewExecutor, "_run_session", run_session)
    fake_route.detail = _terminal_detail(_REPORT)
    text, usage = run_deep_self_review(review_repo, review_drive, FakeLLM(), lambda _m: None,
                                      task_id="deep-wire", slot=_session_row())
    starts = [body for gateway in fake_route.instances for body in gateway.start_requests]
    if expected == 0:
        assert not starts
        assert (usage["execution_status"], usage["reason_code"]) == ("infra_failed", "deep_self_review_error")
        row = usage["host_notice_row"]
        cause = "ReviewRouteUnavailable: review window ended before the start"
        assert text == row["record"] and cause in text and cause in row["notice"]["details"]
        return

    assert text.endswith(_REPORT), text
    [body] = starts
    assert ("maxSeconds" in body) is (expected is not None)
    assert body.get("maxSeconds") == expected


def test_a_deep_session_speaks_before_its_send_in_the_reviews_own_line_and_under_one_name(
        review_repo, review_drive, monkeypatch):
    """What a long step before the send says, its private code copy (``CopyWatch``), reaches the owner like the rest."""
    from ouroboros import review_execution

    told, sent = [], []

    def session(*, invocation, **_options):
        sent.append(invocation)
        raise review_execution.ReviewRouteUnavailable("no engine", code="engine_unavailable")
    monkeypatch.setattr(review_execution, "run_delegated_review_session", session)
    monkeypatch.setattr(review_execution, "session_route_for_review_slot", lambda _slot: review_execution.review_session_route())
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda _row: "")
    run_deep_self_review(review_repo, review_drive, FakeLLM(), told.append, task_id="deep-line", slot=_session_row())
    [invocation] = sent
    invocation.progress("its copy is still being written")
    assert told[-1] == "its copy is still being written"
    assert invocation.reviewer == "Deep-review reviewer codex=gpt-5.6-sol"


@pytest.mark.parametrize("gap", [False, True])
def test_deep_report_offers_the_saved_a_or_its_gap_without_promoting_a(review_repo, review_drive, monkeypatch, gap):
    import re

    from ouroboros import review_execution
    from ouroboros.tools.query_data import _query_data
    from ouroboros.tools.tool_context import ToolContext

    earlier = "Ранний отчёт — не ответ 🙂\n" * 5000

    class _Pair(_FakeSessionExecutor):
        def execute(self):
            attempt = super().execute()
            attempt.message["earlier_assistant_output"] = ({"unavailable": "artifact_unavailable"} if gap else {"text": earlier})
            return attempt

    monkeypatch.setattr(review_execution, "_review_route_executor", _Pair)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    text, _ = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None,
                                   task_id="dsr-pair", slot=_session_row())
    assert text.endswith(_REPORT) and earlier[:100] not in text
    if gap:
        assert "Earlier report unavailable (artifact_unavailable)" in text
    else:
        match = re.search(r"sha256='([a-f0-9]{64})', select='(message\.earlier_assistant_output\.text)', max_bytes=(\d+)", text)
        assert match, text
        ctx = ToolContext(repo_dir=review_repo, drive_root=review_drive, task_id="dsr-pair")
        answer = json.loads(_query_data(ctx, op="blob", sha256=match[1], select=match[2], max_bytes=int(match[3])))
        assert answer["data"] == earlier


def test_a_report_never_served_whole_fails_and_keeps_its_saved_a_addressable(review_repo, review_drive, monkeypatch):
    import re

    from ouroboros import review_execution
    from ouroboros.tools.query_data import _query_data
    from ouroboros.tools.tool_context import ToolContext

    earlier = {"text": "Ранний отчёт — не ответ.", "official_final_unavailable": "http_413: over the artifact limit",
               "official_final_retry": "changed_input"}

    class _Unreadable(_FakeSessionExecutor):
        def execute(self):
            return ReviewAttemptResult(message={"content": "", "session_transcript": "", "earlier_assistant_output": earlier,
                                                "delegated_run_id": "run-1", "verdict_method": "report"},
                                       usage={"provider": "claudexor", "resolved_model": "gpt-5.6-sol"}, raw_text="")

    monkeypatch.setattr(review_execution, "_review_route_executor", _Unreadable)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None,
                                       task_id="dsr-unreadable", slot=_session_row())
    assert usage["execution_status"] == "infra_failed" and "could not be read whole" in text
    assert earlier["text"] not in text and "empty response" not in text
    match = re.search(r"sha256='([a-f0-9]{64})', select='(message\.earlier_assistant_output\.text)', max_bytes=(\d+)", text)
    assert match, text
    ctx = ToolContext(repo_dir=review_repo, drive_root=review_drive, task_id="dsr-unreadable")
    assert json.loads(_query_data(ctx, op="blob", sha256=match[1], select=match[2], max_bytes=int(match[3])))["data"] == (
        earlier["text"])


@pytest.mark.parametrize("unrequested", [True, False], ids=["before-start", "engine-refusal"])
def test_retrieving_failure_is_typed_and_recorded_never_a_report(review_repo, review_drive, monkeypatch, unrequested):
    import ouroboros.review_execution as review_execution
    from ouroboros.review_ledger import load_record
    from ouroboros.review_session_custody import review_claim_failure
    from ouroboros.reviewer_slot_config import public_slot_executions
    from ouroboros.tools import review_change
    from ouroboros.tools.registry import ToolContext

    code = "route_disabled" if unrequested else "engine_claim_refused"

    def refuse(*_args, **_kwargs):
        if unrequested:
            raise ReviewRouteUnavailable("delegated review route unavailable: route_disabled", code=code)
        raise review_claim_failure(code, "The engine declined the start", {"status": "refused", "cost_kind": "unknown"})

    monkeypatch.setattr(review_execution, "session_route_for_review_slot" if unrequested else "run_delegated_review_session", refuse)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    monkeypatch.setattr(review_change, "system_review_row", lambda *_: _session_row())
    monkeypatch.setattr(review_change, "_system_tree", lambda _: ("1" * 40, "2" * 40))
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: review_drive / "last.json")
    ctx = ToolContext(repo_dir=review_repo, system_repo_dir=review_repo, drive_root=review_drive, task_id="dsr-refusal")
    result = review_change.run_system_review(ctx, llm=object())
    text, usage = result["report"], result["usage"]
    assert not result["report_delivered"] and text.startswith("Deep self-review failed: ReviewRouteUnavailable:")
    assert usage["execution_status"] == "infra_failed" and usage["reason_code"] == "deep_self_review_error"
    # The host ends it: its row is a System notice whose details keep the executor's refusal (DESIGN principle 7).
    assert usage["terminal_origin"] == "host_notice"
    reason = "delegated review route unavailable" if unrequested else "The engine declined the start"
    assert reason in text and reason in usage["host_notice_row"]["notice"]["details"]
    assert usage["deep_review_memory"]["total"] == 6 and usage["delegated_run_started"] is False
    assert (usage.get("delegated_start_unrequested") is True) == unrequested
    saved = reviewer_slot_last_executions()
    last = saved[_DEEP_SLOT_ID]
    assert public_slot_executions(saved)[_DEEP_SLOT_ID]["cost"] == (
        {"kind": "usd", "usd": 0.0} if unrequested else {"kind": "unknown", "usd": None})
    [seat] = load_record(review_drive, result["record_id"])["rows"]
    assert last["surface"] == "deep_self_review" and last["effective"] == {"route": "", "model": ""}
    assert seat["effective"]["route"] == "" and not seat.get("physical_dispatch_observed")
    assert seat["operation_state"] == ("not_dispatched" if unrequested else "settled")
    assert result["cost"] == {"usd": 0.0, "unknown": not unrequested}
    assert (result["aggregate"] == "NOT_DISPATCHED") == unrequested
    for row in (last, seat, result["rows"][0]):
        assert row["failure_code"] == code
        assert (row["failure_details"].get("delegated_start_unrequested") is True) == unrequested
        assert row["status"] == ("not_dispatched" if unrequested else "error")
        assert (row["cost_kind"], row["cost_usd"]) == (("measured", 0.0) if unrequested else ("unknown", None))


def test_memory_fact_precedes_every_runs_as_record_and_rides_the_returned_usage(review_repo, review_drive, monkeypatch):
    """Round 3, ONE class: on all three retrieving paths — responded, empty
    response, executor exception — the usage handed to the «Выполняется как»
    record carries `deep_review_memory`, and so does the usage the caller
    receives (a typed failure included). The durable D22 projection persists
    route/model/status/capability_delta and typed failure facts ONLY: the
    memory fact is intentionally absent there (no deep-review-only field on a
    cross-surface SSOT) — its durable disclosure is the header and the usage."""
    import ouroboros.review_execution as review_execution

    class _Empty(_FakeSessionExecutor):
        def execute(self):
            return ReviewAttemptResult(message={"content": " "}, usage={"resolved_model": "gpt-5.6-sol"}, raw_text=" ")

    class _Boom(_FakeSessionExecutor):
        def execute(self):
            raise RuntimeError("socket reset")

    recorded = []
    real_record = deep_self_review._record_execution

    def spy(slot, usage, *, status, **rest):  # a pass-through: the real record gets every argument (keep_on included)
        recorded.append((status, dict(usage)))
        real_record(slot, usage, status=status, **rest)

    monkeypatch.setattr(deep_self_review, "_record_execution", spy)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    for executor_cls, status, prefix in (
        (_FakeSessionExecutor, "responded", "<!-- deep-review provenance"),
        (_Empty, "error", "⚠️ Model returned an empty response"),
        (_Boom, "error", "Deep self-review failed: RuntimeError: socket reset"),
    ):
        recorded.clear()
        monkeypatch.setattr(review_execution, "_review_route_executor", executor_cls)
        text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
        assert text.startswith(prefix), (executor_cls.__name__, text[:80])
        assert [s for s, _ in recorded] == [status]
        handed = recorded[0][1]
        assert handed["deep_review_memory"]["total"] == 6 and handed["deep_review_memory"]["inlined"] == 3
        assert usage["deep_review_memory"] == handed["deep_review_memory"]
        if status == "error":
            assert usage["execution_status"] == "infra_failed" and usage["reason_code"] == "deep_self_review_error"
        last = reviewer_slot_last_executions()[_DEEP_SLOT_ID]
        assert last["status"] == status and last["surface"] == "deep_self_review"
        if executor_cls is _Boom:
            assert last["cost_usd"] is None and "cost" not in usage  # a lost answer proves no zero
        assert last["requested"]["session_target"] == "codex=gpt-5.6-sol" and "capability_delta" in last
        assert "deep_review_memory" not in json.dumps(last)  # intentionally absent from the durable projection


def test_availability_follows_the_row_not_the_model_key(env, monkeypatch):
    """Route-aware availability (`deep_review_route`, the ONE availability
    reader — agent, tool and runner all call it): an api row needs its model's
    credentials (a bare route and a subagent reference read the SAME rule), a
    session row needs a healthy delegated route (the substrate's own reader),
    and with no row named it is the direct Main row's (decision 3A)."""
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    reason, identity = deep_review_route(_row())
    assert reason.startswith("no OpenRouter or direct OpenAI credentials for openai/fake-deep") and identity is None
    assert deep_review_route(_native_row())[0] == reason
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert deep_review_route(_row()) == ("", "openai/fake-deep")
    assert deep_review_route(_native_row()) == ("", "openai/fake-deep")

    import ouroboros.claudexor_daemon as daemon
    import ouroboros.subagents as subagents

    class _Gateway:
        def close(self):
            pass

    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda **_k: _Gateway())
    health = {"answer": ("", "")}
    seen = []

    def _route_health(gateway, route_id, shape, *, route_model="", pinned_profile=""):
        seen.append((route_id, route_model, pinned_profile))
        return health["answer"]

    monkeypatch.setattr(subagents, "route_health", _route_health)
    assert deep_review_route(_session_row()) == ("", "codex=gpt-5.6-sol")
    assert seen == [("codex", "gpt-5.6-sol", "lagoon")]  # the pin narrows the quota judgement
    health["answer"] = ("subscription_window_exhausted", "2026-09-03T00:00:00Z")
    assert deep_review_route(_session_row()) == ("subscription_window_exhausted", None)
    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda **_k: (_ for _ in ()).throw(RuntimeError("daemon down")))
    assert deep_review_route(_session_row())[0].startswith("agent_service_unavailable: RuntimeError")
    assert deep_review_route(_row("agent_session", "=bad", session_target="=bad")) == ("session_target_unparsable", None)
    # No row named: the direct Main row — the catalog's review marks do not
    # decide `/review`'s executor.
    env.setenv("OUROBOROS_MODEL", "openai/main-model")
    assert deep_review_route() == ("", "openai/main-model")


def test_unavailable_row_never_runs_and_returns_typed_usage(review_repo, review_drive, monkeypatch, env):
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    llm = mock.Mock()
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_row())
    assert text.startswith("Deep self-review is unavailable: no OpenRouter or direct OpenAI credentials for openai/fake-deep")
    assert (usage["execution_status"], usage["reason_code"]) == ("infra_failed", "deep_self_review_unavailable")
    assert usage["terminal_origin"] == "host_notice" and usage["host_notice_row"]["notice"]["step"] == "choose_reviewer"
    assert "no OpenRouter or direct OpenAI credentials" in usage["host_notice_row"]["notice"]["details"]
    assert not llm.chat.called
    env.setenv("OUROBOROS_MODEL", "openai/main-model")
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None)
    assert text.startswith("Deep self-review is unavailable: no OpenRouter or direct OpenAI credentials for openai/main-model")
    assert usage["reason_code"] == "deep_self_review_unavailable" and not llm.chat.called


def test_agent_keeps_the_previous_report_when_the_review_fails(tmp_path, monkeypatch):
    """`memory/deep_review.md` is overwritten ONLY by a delivered report: a
    typed failure goes to the task result and a typed `task_error` event. The
    worker runs `review_change(subject=system, surface=system)` and links its
    record in the task's answer."""
    import ouroboros.agent as agent_module
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.review_ledger import load_record

    repo = tmp_path / "repo"
    repo.mkdir()
    drive = tmp_path / "drive"
    (drive / "memory").mkdir(parents=True)
    (drive / "logs").mkdir()
    (drive / "memory" / "deep_review.md").write_text("PREVIOUS REPORT", encoding="utf-8")
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(agent_module, "build_llm_messages", lambda **_k: ([], {}))
    answers = []
    monkeypatch.setattr(agent_module, "emit_task_results", lambda *a, **_k: answers.append(a[5]))
    outcome = {"value": ("❌ Deep self-review unavailable: no provider credentials for openai/x. Run /review …",
                         {"execution_status": "infra_failed", "reason_code": "deep_self_review_unavailable"})}
    monkeypatch.setattr(deep_self_review, "run_deep_self_review", lambda *_a, **_k: outcome["value"])
    agent = OuroborosAgent(Env(repo_dir=repo, drive_root=drive))
    task = {"id": "dsr-agent", "type": "deep_self_review", "chat_id": 1, "text": "owner:/review",
            "metadata": {"deadline_at": "2099-01-01T00:00:00+00:00"}}
    events = agent.handle_task(task)
    assert (drive / "memory" / "deep_review.md").read_text(encoding="utf-8") == "PREVIOUS REPORT"
    rows = [json.loads(line) for line in (drive / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    errors = [r for r in rows if r.get("type") == "task_error" and r.get("task_id") == "dsr-agent"]
    assert errors and errors[0]["reason_code"] == "deep_self_review_unavailable"
    assert any(e.get("type") == "llm_usage" and e.get("category") == "deep_self_review" for e in events)
    # A delivered report overwrites it, the deadline reaches the review, and the
    # answer links the surface=system record that keeps the report.
    seen = {}

    def _ok(*_args, **kwargs):
        seen.update(kwargs)
        return "<!-- deep-review provenance: delivery=native_tool_rounds -->\n_x_\n\nNEW REPORT", {"resolved_model": "openai/x", "cost": 0.0}

    monkeypatch.setattr(deep_self_review, "run_deep_self_review", _ok)
    events = agent.handle_task(task)
    assert (drive / "memory" / "deep_review.md").read_text(encoding="utf-8").endswith("NEW REPORT")
    assert seen["task_id"] == "dsr-agent" and seen["deadline_at"] == "2099-01-01T00:00:00+00:00"
    assert seen["slot"].slot_id == "main"
    usage_events = [e for e in events if e.get("type") == "llm_usage"]
    assert usage_events and usage_events[0]["model"] == "openai/x"
    body, link = answers[-1].rsplit("\n\nReview record: ", 1)
    assert body.endswith("NEW REPORT") and link.endswith(" (surface=system)")
    record = load_record(drive, link.split(" ", 1)[0])
    assert record["surface"] == "system" and [seat["seat_id"] for seat in record["rows"]] == ["main"]


# ---------------------------------------------------------------------------
# Fix batch №1 — provenance truthfulness (items 11, 13, 15, 23).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bound", ["absent", None, 0])
def test_native_header_has_context_facts_without_an_invented_cap(bound):
    usage = {"native_transcript_chars": 917_662, "native_context": {
        "serialized_chars": 917_662, "view_revision": "current-view",
        "window": {"window_tokens": 1_000_000, "status": "confirmed", "stale": True,
                   "observed_at": "2026-10-01T00:00:00Z", "model": "review/current",
                   "asserted_window_tokens": None, "model_route": {"route_fp": "current-route"}},
        "previous_request": {"prompt_tokens": 300_923, "round": 23, "view_revision": "previous-view",
                             "model": "review/previous", "provider": "openrouter", "ledger_attempt_ids": ["physical-23"],
                             "requested_model": "review/requested", "requested_profile": "profile-23", "route": {}},
        "output_allowance_tokens": 65_536,
    }}
    if bound != "absent":
        usage["native_transcript_bound"] = bound
    header = deep_self_review._provenance_header(
        "native_tool_rounds", "review/current", usage, {"inlined": 0, "total": 6, "dispositions": {}},
        {}, "Context facts", incomplete="none")
    assert "serialized_chars_diagnostic=917662" in header
    assert "context_view_revision=current-view" in header
    assert "window_tokens=1000000" in header and "window_stale=True" in header
    assert "window_observed_at=2026-10-01T00:00:00Z" in header
    assert "previous_prompt_tokens=300923" in header and "previous_request_view_revision=previous-view" in header
    assert "previous_request_model=review/previous" in header and "previous_request_ledger_attempt_ids=['physical-23']" in header
    assert "output_allowance_tokens=65536" in header
    assert "transcript=" not in header and "landing=" not in header and "free_tokens=" not in header


def test_native_header_preserves_unknown_and_historical_facts():
    memory = {"inlined": 0, "total": 6, "dispositions": {}}
    usage = {"native_context": {"serialized_chars": None, "window": {"window_tokens": 0, "status": "unknown"},
                                "previous_request": None, "output_allowance_tokens": None}}
    header = deep_self_review._provenance_header("native_tool_rounds", "m", usage, memory, {}, "Facts", incomplete="none")
    assert "serialized_chars_diagnostic=unknown" in header and "window_tokens=unknown" in header
    assert "previous_prompt_tokens=unknown" in header and "output_allowance_tokens=unknown" in header
    legacy = {"native_transcript_chars": 49_999, "native_transcript_bound": 50_000,
              "native_landing_notified": True, "native_landing_sent": False, "native_end_reason": "transcript_bound"}
    header = deep_self_review._provenance_header("native_tool_rounds", "m", legacy, memory, {}, "Legacy", incomplete="transcript_bound")
    assert "transcript=49999/50000" in header and "landing=True/False" in header
    assert "incomplete=transcript_bound" in header and "previous_prompt_tokens=" not in header


def test_header_sanitizes_hostile_values_and_builds_session_facts_by_construction(review_repo, review_drive, monkeypatch):
    """Item 13: a resolved model carrying `-->` and a newline cannot close the
    comment or break the line; a session's fact set has no rounds/receipts and
    `attestation=unobserved` by construction; long values are bounded."""
    import ouroboros.review_execution as review_execution

    hostile = "gpt-->\ninjected --> " + "x" * 300

    class _Hostile(_FakeSessionExecutor):
        def execute(self):
            result = super().execute()
            usage = dict(result.usage, resolved_model=hostile, native_rounds=9, native_tool_receipts=[{"tool": "read_file"}])
            return ReviewAttemptResult(message=result.message, usage=usage, raw_text=result.raw_text)

    monkeypatch.setattr(review_execution, "_review_route_executor", _Hostile)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    text, _usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
    comment, human = text.split("\n")[0], text.split("\n")[1]
    assert comment.startswith("<!-- deep-review provenance: ") and comment.endswith(" -->")
    assert comment.count("-->") == 1 and "\n" not in comment
    assert "model=gpt-> injected -> xxxx" in comment and "OMISSION NOTE" in comment  # bounded, disclosed
    assert "rounds=" not in comment and "receipts=" not in comment and "attestation=unobserved" in comment
    assert human.startswith("_") and human.endswith("_") and "\n" not in human
    # The HUMAN line is bounded and sanitized too: the hostile model rides it
    # through `_header_value` (no comment terminator, bounded with the disclosed marker).
    assert "-->" not in human and "OMISSION NOTE" in human and "x" * 121 not in human
    # A hostile session TARGET on the row is bounded the same way.
    hostile_row = ConfiguredReviewerSlot(slot_id=_DEEP_SLOT_ID, kind="agent_session",
                                         target_id="codex=" + "t" * 200 + "-->\nx", session_target="codex=" + "t" * 200 + "-->\nx")
    text2, _u = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=hostile_row)
    human2 = text2.split("\n")[1]
    assert "-->" not in human2 and "\n" not in human2 and "OMISSION NOTE" in human2 and "t" * 121 not in human2


def test_memory_dispositions_are_disclosed_per_whitelisted_entry(review_repo, tmp_path, monkeypatch):
    """Item 23: a partially initialized data root — one inlined, one empty, one
    oversized, three missing — is disclosed per entry in the task text, the
    usage fact and the header, on the retrieving delivery and the packed one."""
    drive = tmp_path / "partial"
    (drive / "memory" / "knowledge").mkdir(parents=True)
    (drive / "state").mkdir()
    (drive / "memory" / "identity.md").write_text("I am Ouroboros.\n", encoding="utf-8")
    (drive / "memory" / "scratchpad.md").write_text("   \n", encoding="utf-8")
    (drive / "memory" / "WORLD.md").write_text("w" * (1_048_576 + 1), encoding="utf-8")
    task, facts = deep_self_review._retrieving_task(review_repo, drive)
    expected = {
        "memory/identity.md": "inlined", "memory/scratchpad.md": "empty", "memory/registry.md": "missing",
        "memory/WORLD.md": "oversized", "memory/knowledge/overview.md": "missing",
        "memory/knowledge/index-full.md": "missing",
    }
    assert facts["memory"] == {"inlined": 1, "total": 6, "dispositions": expected}
    assert "## FILE: drive/memory/identity.md\nI am Ouroboros.\n" in task
    assert "## FILE: drive/memory/scratchpad.md" not in task and "## FILE: drive/memory/WORLD.md" not in task
    line = next(l for l in task.splitlines() if l.startswith("Memory dispositions (6 whitelisted): "))
    for rel, disposition in expected.items():
        assert f"{rel} {disposition}" in line
    # The native episode carries the same fact into usage and the header.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    llm = _ScriptedLLM([{"content": _REPORT}])
    text, usage = run_deep_self_review(review_repo, drive, llm, lambda _m: None, slot=_native_row())
    assert usage["deep_review_memory"]["dispositions"] == expected
    comment = text.split("\n")[0]
    assert "memory=1/6" in comment
    assert ("memory_missing=registry.md,overview.md,index-full.md, "
            "memory_empty=scratchpad.md, memory_oversized=WORLD.md, coverage=") in comment
    # Worst case — every whitelisted file omitted under ONE disposition — still fits the value bound.
    from ouroboros.deep_self_review import _HEADER_VALUE_MAX_CHARS, _MEMORY_WHITELIST
    worst = ",".join(rel.rsplit("/", 1)[-1] for rel in _MEMORY_WHITELIST)
    assert len(worst) <= _HEADER_VALUE_MAX_CHARS
    assert "memory 1/6 inlined (omitted: scratchpad.md empty, registry.md missing, WORLD.md oversized" in text.split("\n")[1]


def test_native_read_extent_rides_the_receipts_and_drives_coverage(review_repo, review_drive, monkeypatch):
    """Item 20 end to end: the reader's own window facts reach the receipts
    (extended contract: start_line/end_line/total_lines/eof), two chunks that
    cover inspection.md read as `read`, one line as `partial`, a data-root inspection.md
    as `missing`, and an episode-truncated read counts only delivered lines."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    from ouroboros.tools.scope_required_sources import source_text_identity

    (review_repo / "inspection.md").write_text(_BIBLE, encoding="utf-8")

    def required():
        return [{"root": "active_workspace", "path": "inspection.md",
                 **source_text_identity((review_repo / "inspection.md").read_bytes())}]
    total = len(_BIBLE.splitlines())
    half = total // 2
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "inspection.md", "max_lines": half}, "c1")]},
        {"tool_calls": [_tool_call("read_file", {"path": "inspection.md", "start_line": half + 1, "max_lines": 500}, "c2")]},
        {"content": _REPORT},
    ])
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row(), required_sources=required())
    receipts = usage["native_tool_receipts"]
    assert receipts[0]["outcome"] == "executed"  # the outcome vocabulary is unchanged
    assert (receipts[0]["start_line"], receipts[0]["end_line"], receipts[0]["total_lines"], receipts[0]["eof"]) == (1, half, total, False)
    assert (receipts[1]["start_line"], receipts[1]["end_line"], receipts[1]["eof"]) == (half + 1, total, True)
    assert "coverage=inspection.md:read" in text and "inspection.md read in full" in text
    assert not [d for d in usage.get("capability_delta", []) if d["reason"].startswith("deep_review_")]

    # One line: partial, with the fraction in the header and a typed delta.
    llm = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": "inspection.md", "max_lines": 1}, "c1")]}, {"content": _REPORT}])
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row(), required_sources=required())
    assert f"coverage=inspection.md:partial({len(_BIBLE.splitlines(keepends=True)[0]) / len(_BIBLE):.2f})" in text
    assert f"inspection.md {len(_BIBLE.splitlines(keepends=True)[0]) / len(_BIBLE):.0%} read ({len(_BIBLE.splitlines(keepends=True)[0])}/{len(_BIBLE)} characters)" in text
    delta = next(d for d in usage["capability_delta"] if d["reason"] == "deep_review_mandatory_read_partial")
    assert delta["effective"] == f"{len(_BIBLE.splitlines(keepends=True)[0])} of {len(_BIBLE)} characters of inspection.md delivered (merged receipts)"

    # An inspection.md under the DATA plane does not satisfy the repository read.
    (review_drive / "inspection.md").write_text(_BIBLE, encoding="utf-8")
    llm = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": "inspection.md", "root": "runtime_data"}, "c1")]}, {"content": _REPORT}])
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row(), required_sources=required())
    assert usage["native_tool_receipts"][0]["root"] == "runtime_data" and usage["native_tool_receipts"][0]["eof"] is True
    assert usage["native_tool_receipts"][0]["opened_root"] == "runtime_data"  # the opened root never credits a data-plane read
    assert "coverage=inspection.md:missing" in text

    # The bounded read page still cuts long results, independently of episode size.
    (review_repo / "inspection.md").write_text("".join(f"line {i:05d} " + "b" * 60 + "\n" for i in range(4000)), encoding="utf-8")
    llm = _ScriptedLLM([{"tool_calls": [_tool_call("read_file", {"path": "inspection.md"}, "c1")]}, {"content": _REPORT}])
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row(), required_sources=required())
    receipt = usage["native_tool_receipts"][0]
    assert receipt["total_lines"] == 4000 and receipt["start_line"] == 1
    assert receipt["end_line"] < 4000 and receipt["eof"] is False
    tool_msg = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"][0]["content"]
    # Source labels begin at zero; receipt line addresses begin at one.
    body = tool_msg.split("\n⚠️ RESULT TRUNCATED", 1)[0]  # the notice opens with its OWN newline: judge the delivered body only
    assert body != tool_msg and f"line {receipt['end_line'] - 1:05d} " + "b" * 60 + "\n" in body
    assert f"line {receipt['end_line']:05d} " + "b" * 60 + "\n" not in body  # a cut on a line's last character is not that line complete
    assert "coverage=inspection.md:partial(" in text


def test_a_registry_refused_read_never_inherits_the_previous_reads_extent(review_repo, review_drive, monkeypatch):
    """The stamp-leak class (round 3): a `read_file` the registry refuses BEFORE
    dispatch (its binding layer — path traversal) never reaches the reader, so
    it carries NO extent, and its `..` path is never folded onto `inspection.md`:
    after a real read of another file the mandatory read is `missing` with
    its typed delta; after a real PARTIAL read of inspection.md the traversal
    shapes never lift it to `read`."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    from ouroboros.tools.scope_required_sources import source_text_identity

    (review_repo / "inspection.md").write_text(_BIBLE, encoding="utf-8")

    def required():
        return [{"root": "active_workspace", "path": "inspection.md",
                 **source_text_identity((review_repo / "inspection.md").read_bytes())}]
    # ONE traversal shape at the coverage level; the refusal trio itself is the
    # executor suite's receipt-level pin (test_read_file_receipts_carry_the_delivered_extent).
    shapes = ("a/../inspection.md", "/inspection.md")
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "docs/ARCHITECTURE.md"}, "c1")]
                       + [_tool_call("read_file", {"path": p}, f"c{i}") for i, p in enumerate(shapes, 2)]},
        {"content": _REPORT},
    ])
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row(), required_sources=required())
    receipts = usage["native_tool_receipts"]
    assert receipts[0]["path"] == "docs/ARCHITECTURE.md" and receipts[0]["eof"] is True
    tool_msgs = {m["tool_call_id"]: m["content"] for m in llm.calls[1]["messages"] if m.get("role") == "tool"}
    for i, p in enumerate(shapes, 1):
        assert tool_msgs[f"c{i + 1}"].startswith("⚠️ READ_FILE_ERROR") and receipts[i]["path"] == p
        assert receipts[i]["outcome"] == "executed"  # the registry answered with text; the vocabulary is unchanged
        assert not any(k in receipts[i] for k in ("start_line", "end_line", "total_lines", "eof", "opened_path", "opened_root")), receipts[i]
    assert "coverage=inspection.md:missing" in text and "inspection.md NOT read" in text
    assert "deep_review_mandatory_read_missing" in [d["reason"] for d in usage["capability_delta"]]
    # A real PARTIAL read followed by a traversal shape stays partial — never `read`.
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "inspection.md", "max_lines": 1}, "c1"),
                        _tool_call("read_file", {"path": "a/../inspection.md"}, "c2")]},
        {"content": _REPORT},
    ])
    text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=_native_row(), required_sources=required())
    assert f"coverage=inspection.md:partial({len(_BIBLE.splitlines(keepends=True)[0]) / len(_BIBLE):.2f})" in text
    assert "total_lines" not in usage["native_tool_receipts"][1]
    # The path rule itself: `..` is kept as spelled (matches no mandatory read);
    # a clean relative or in-repo absolute spelling still normalizes.
    assert deep_self_review._repo_relative("a/../inspection.md", review_repo) == "a/../inspection.md"
    assert deep_self_review._repo_relative("inspection.md/../inspection.md", review_repo) == "inspection.md/../inspection.md"
    assert deep_self_review._repo_relative("./docs//ARCHITECTURE.md", review_repo) == "docs/ARCHITECTURE.md"
    assert deep_self_review._repo_relative(str(review_repo / "inspection.md"), review_repo) == "inspection.md"
    # Feed an actual Windows-normalized spelling through the POSIX receipt owner.
    # It uses posixpath directly and no longer imports an OS-native path module.
    windows_path = ntpath.normpath("./docs//ARCHITECTURE.md")
    assert deep_self_review._repo_relative(windows_path, review_repo) == "docs/ARCHITECTURE.md"
    assert deep_self_review._repo_relative("./docs//ARCHITECTURE.md", review_repo) == "docs/ARCHITECTURE.md"
    assert deep_self_review._repo_relative(".\\docs\\ARCHITECTURE.md", review_repo) == "docs/ARCHITECTURE.md"
    assert deep_self_review._repo_relative("a\\..\\inspection.md", review_repo) == "a/../inspection.md"



# ---------------------------------------------------------------------------
# Fix batch №1 — custody / ownership (items 4, 14, 8, 17).
# ---------------------------------------------------------------------------


def test_empty_retrieving_response_is_an_error_row_never_a_responded_review(review_repo, review_drive, monkeypatch):
    import ouroboros.review_execution as review_execution

    class _Empty(_FakeSessionExecutor):
        def execute(self):
            result = super().execute()
            return ReviewAttemptResult(message={"content": "  "}, usage=result.usage, raw_text="  ")

    monkeypatch.setattr(review_execution, "_review_route_executor", _Empty)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
    assert text.startswith("⚠️ Model returned an empty response")
    assert usage["execution_status"] == "infra_failed" and usage["reason_code"] == "deep_self_review_error"
    last = reviewer_slot_last_executions()[_DEEP_SLOT_ID]
    assert last["status"] == "error" and last["surface"] == "deep_self_review"


def test_coverage_deltas_never_mutate_the_executors_usage(review_repo, review_drive, monkeypatch):
    """Item 14: `dict(attempt.usage)` is shallow — the appended coverage delta
    must land on THIS record's copy, never on the list the executor owns."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    import ouroboros.review_native_episode as native_episode
    from ouroboros.tools.scope_required_sources import source_text_identity

    executor_list = [{"reason": "native_transcript_bound_before_final_answer"}]
    # A retained legacy actor result stays unchanged when current coverage adds a delta.
    attempt = ReviewAttemptResult(message={"content": _REPORT}, raw_text=_REPORT,
                                  usage={"capability_delta": executor_list})
    monkeypatch.setattr(native_episode.NativeToolRoundReviewExecutor, "execute", lambda self: attempt)
    required = [{"root": "active_workspace", "path": "inspection.md", **source_text_identity(b"inspect me")}]
    _text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None,
                                       slot=_native_row(), required_sources=required)
    assert [d["reason"] for d in executor_list] == ["native_transcript_bound_before_final_answer"]
    assert [d["reason"] for d in usage["capability_delta"]] == [
        "native_transcript_bound_before_final_answer", "deep_review_mandatory_read_missing"]
    assert usage["capability_delta"] is not executor_list and len(executor_list) == 1


def test_budget_exhaustion_propagates_out_of_the_review(review_repo, review_drive, monkeypatch):
    """Item 8: the paid ledger's refusal is budget vocabulary, not a review
    error — it must reach agent.py's `except BudgetExceeded: raise` rail."""
    import ouroboros.review_execution as review_execution
    from ouroboros.usage_accounting import BudgetExceeded

    class _Broke(_FakeSessionExecutor):
        def execute(self):
            raise BudgetExceeded("root budget exhausted")

    monkeypatch.setattr(review_execution, "_review_route_executor", _Broke)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    errors = []
    monkeypatch.setattr("ouroboros.triad_review.emit_review_execution_error", lambda *a, **kw: errors.append(a))
    with pytest.raises(BudgetExceeded):
        run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
    assert not errors
    # ...while any other executor failure stays a typed, returned review error.
    class _Boom(_FakeSessionExecutor):
        def execute(self):
            raise RuntimeError("socket reset")

    monkeypatch.setattr(review_execution, "_review_route_executor", _Boom)
    text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, slot=_session_row())
    assert text.startswith("Deep self-review failed: RuntimeError: socket reset")
    assert usage["reason_code"] == "deep_self_review_error" and usage["terminal_origin"] == "host_notice"


def test_slot_override_with_an_empty_target_or_unknown_kind_is_refused_typed(review_repo, review_drive, monkeypatch):
    """Item 17: a caller-built row never buys a paid call with `model=""`."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    llm = mock.Mock()
    for row, fragment in (
        (_row(target=""), "has no target"),
        (_row(target="   "), "has no target"),
        (_row("agent_session", "", session_target=""), "has no target"),
        (ConfiguredReviewerSlot(slot_id=_DEEP_SLOT_ID, kind="bogus", target_id="openai/x"), "unknown route kind 'bogus'"),
    ):
        reason, identity = deep_review_route(row)
        assert fragment in reason and identity is None, (row, reason)
        text, usage = run_deep_self_review(review_repo, review_drive, llm, lambda _m: None, slot=row)
        assert text.startswith("Deep self-review is unavailable: ") and fragment in text
        assert usage["reason_code"] == "deep_self_review_unavailable" and fragment in usage["host_notice_row"]["notice"]["details"]
    assert not llm.chat.called


@pytest.mark.parametrize('access', ['readonly', 'full'])
def test_selected_catalog_session_keeps_rights_and_each_explicit_deep_call_is_new(
        review_repo, review_drive, monkeypatch, access):
    from ouroboros.reviewer_slot_config import catalog_review_row
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
    import ouroboros.review_execution as review_execution

    set_review_pool(monkeypatch, pool_roster(pool_seat(
        'selected-session', 'codex=gpt-5.6-sol', kind='agent_session', access=access)))
    row = catalog_review_row(None, 'selected-session')
    _FakeSessionExecutor.instances = []
    monkeypatch.setattr(review_execution, '_review_route_executor', _FakeSessionExecutor)
    monkeypatch.setattr(deep_self_review, '_session_route_reason', lambda row: '')
    for _ in range(2):
        text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None,
                                           task_id='same-task', slot=row)
        assert text.endswith(_REPORT)
    first, second = [ex.assignment for ex in _FakeSessionExecutor.instances]
    assert first.call_id != second.call_id
    for assignment in (first, second):
        assert assignment.slot.session_access == access
        assert bool(assignment.request.checking_source) is (access == 'full')
        assert assignment.request.policy['native_data_root'] == str(review_drive)
        assert 'I am Ouroboros.' in assignment.request.session_task


def test_the_retrieving_task_inlines_the_bodys_dated_facts(review_repo, tmp_path):
    """The deep self-review reads the same ``vitals`` every turn's Runtime section carries, in one
    line beside the memory whitelist: the trend judgment has the numbers without a tool call."""
    drive = tmp_path / "drive"
    (drive / "memory").mkdir(parents=True)
    (drive / "logs").mkdir()
    (drive / "logs" / "supervisor.jsonl").write_text(
        '{"ts": "2001-10-25T18:00:00+00:00", "type": "boot", "branch": "ouroboros", "sha": "abcdef1234567890"}\n',
        encoding="utf-8")
    task, _facts = deep_self_review._retrieving_task(review_repo, drive)
    line = next(l for l in task.splitlines() if l.startswith("Body (the Runtime section's vitals"))
    assert "body as of " in line and "boot 10-25 18:00 ouroboros@abcdef123456" in line  # another day: the day is shown
    assert "runtime python " in line and ", sqlite " in line


@pytest.mark.parametrize("reported,shown", [("", "unreported"), ("gemini-4-neon-high", "gemini-4-neon-high")])
def test_a_family_session_row_never_reports_its_selector_as_the_model_that_ran(review_repo, review_drive, monkeypatch,
                                                                                 reported, shown):
    """``family/<key>`` names no model that ran: with no observation the provenance says unreported; a native row
    still falls back to its own target (``test_session_row_runs_through_the_session_executor_...``)."""
    import ouroboros.review_execution as review_execution

    class _Family(_FakeSessionExecutor):
        def execute(self):
            return ReviewAttemptResult(
                message={"content": _REPORT, "session_transcript": _REPORT, "delegated_run_id": "run-1",
                         "verdict_method": "report"},
                usage={"provider": "claudexor", "delegated_route": "agy", "delegated_run_id": "run-1",
                       "verdict_method": "report", **({"resolved_model": reported} if reported else {})},
                raw_text=_REPORT)

    monkeypatch.setattr(review_execution, "_review_route_executor", _Family)
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda row: "")
    target = "agy=family/gemini-4-neon"
    text, usage = run_deep_self_review(review_repo, review_drive, object(), lambda _m: None, task_id="dsr-family",
                                       slot=_row("agent_session", target, session_target=target, profile_id="lagoon"))
    assert usage.get("resolved_model", "") == reported
    assert f"model={shown}," in text and f"(model {shown})" in text
    assert "model=family/" not in text and "model=agy=family/" not in text


@pytest.mark.parametrize("has_run_dir", [True, False], ids=["missing-file", "managed-no-run-dir"])
def test_cursor_deep_review_reports_an_unobserved_window_as_unreported(
        review_repo, review_drive, monkeypatch, fake_route, has_run_dir):
    from ouroboros import claudexor_daemon
    from tests._delegated_transport_shared import CURSOR_CONTEXT_CATALOG, CURSOR_CONTEXT_SELECTOR

    target = f"cursor={CURSOR_CONTEXT_SELECTOR}"
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", fake_route)
    monkeypatch.setattr(fake_route, "operations", lambda self, **_kw: CURSOR_CONTEXT_CATALOG, raising=False)
    monkeypatch.setattr(fake_route, "agent_capabilities", lambda self: {
        "harnesses": [{**fake_route.catalog_entry, "id": "cursor"}], "runControlKeys": ["strictModel"],
    })
    fake_route.run_dir = None  # Do not let the double write any final-attempt telemetry.
    fake_route.detail = _terminal_detail(_REPORT, model=CURSOR_CONTEXT_SELECTOR)
    if has_run_dir:
        fake_route.detail["summary"]["runDir"] = str(review_drive / "run-without-telemetry")

    row = _row("agent_session", target, session_target=target, access="readonly")
    text, usage = run_deep_self_review(review_repo, review_drive, FakeLLM(), lambda _m: None,
                                       task_id="dsr-cursor-window", slot=row)

    [body] = [body for gateway in fake_route.instances for body in gateway.start_requests]
    assert (body["primaryHarness"], body["model"], body["strictModel"]) == ("cursor", CURSOR_CONTEXT_SELECTOR, True)
    assert text.endswith(_REPORT) and usage["delegated_run_id"] == "run-1"
    assert usage["observed_attempt"] == {} and usage["resolved_model"] == ""
    assert "model=unreported," in text and f"agent session {target} (model unreported)" in text
    assert f"model={target}" not in text and f"model={CURSOR_CONTEXT_SELECTOR}" not in text
