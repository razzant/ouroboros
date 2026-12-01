"""Shared module accessors, ToolContext builders and fixtures for the git+review suites.

Split out of ``tests/test_git_review_pipeline.py`` when that module was
divided by theme. The definitions are verbatim so every sibling suite keeps
the exact seam it was written against; ``git_ctx``/``review_ctx`` are plain
(non-autouse) fixtures, so a suite gets them by importing them. The
``review_status`` read helpers below are shared by the suites whose own
fixtures leave a commit attempt for ``read_attempt`` to read.
"""
import importlib
import os
import subprocess
import sys


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


import re as _re


def _critical_triad_items():
    """Parse critical triad checklist item ids from the frozen CHECKLISTS.md.

    Used to parametrize the NW-2 advisory-downgrade guardrail over EVERY
    critical item (not just ``code_quality``), so a per-item always-block
    hardcode against owner-chosen advisory enforcement (the 58a52c4 class)
    fails the suite. Falls back to a known critical pair if parsing fails so
    the guardrail never silently degrades to zero cases.
    """
    try:
        review = importlib.import_module("ouroboros.tools.review")
        section = review._load_checklist_section()
        items = []
        for line in section.splitlines():
            m = _re.match(r"^\s*\|\s*\d+\s*\|\s*([a-z0-9_]+)\s*\|.*\|\s*critical\s*\|\s*$", line)
            if m:
                items.append(m.group(1))
        # version_bump (item 8) is the incident's triad item; ensure it's present.
        if "version_bump" in items and len(items) >= 5:
            return items
    except Exception:
        pass
    return ["bible_compliance", "code_quality", "version_bump", "security_issues"]


def _get_git_module():
    return importlib.import_module("ouroboros.tools.git")


def _get_review_module():
    return importlib.import_module("ouroboros.tools.review")


def _get_registry_module():
    return importlib.import_module("ouroboros.tools.registry")


def _get_git_ops_module():
    return importlib.import_module("supervisor.git_ops")


def _make_ctx(tmp_path):
    """Create a minimal ToolContext with a temporary git repo."""
    from ouroboros.tools.registry import ToolContext
    repo = tmp_path / "repo"
    repo.mkdir()
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "logs").mkdir(parents=True)
    (drive / "locks").mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(repo), capture_output=True)
    (repo / "dummy.txt").write_text("init", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "branch", "-M", "ouroboros"], cwd=str(repo), capture_output=True)
    return ToolContext(repo_dir=repo, drive_root=drive)


# --- review_status(read_attempt=…): a $0 read of a commit attempt's recorded seats --------------------------


def review_status(ctx, **arguments):
    """The registered ``review_status`` tool's text, called as a model calls it."""
    from ouroboros.tools import preflight_review

    tool = next(tool for tool in preflight_review.get_tools() if tool.name == "review_status")
    assert set(arguments) <= set(tool.schema["parameters"]["properties"]), arguments
    return tool.handler(ctx, **arguments)


def review_status_json(ctx, **arguments):
    import json

    return json.loads(review_status(ctx, **arguments))


def read_seats(read):
    """A ``read_attempt`` result's seats by seat id."""
    return {seat["seat"]: seat for seat in read["seats"]}


def forbid_review_effects(monkeypatch):
    """Every path a $0 read of recorded seats must never reach fails loudly: a send, start, model call, settlement,
    review record, continuation, paid stamp or wave count, and a published seat execution (Settings' last run)."""
    import pytest

    def forbidden(name):
        def fail(*_args, **_kwargs):
            pytest.fail(f"a read of recorded review seats reached {name}")
        return fail
    # Resolve and guard the consumer's writer aliases before patching exports.
    # A first import under a patched review_ledger would retain a stub past teardown.
    for target in ("ouroboros.tools.review_change.write_record", "ouroboros.tools.review_change.revise_record",
                   "ouroboros.review_substrate.run_review_request", "ouroboros.review_substrate.ReviewCoordinator.run",
                   "ouroboros.llm.LLMClient.chat", "ouroboros.review_verdict_extraction._extract_verdict_via_light_model",
                   "ouroboros.claudexor_daemon.ensure_owned_gateway", "ouroboros.claudexor_daemon.read_owned_gateway",
                   "ouroboros.delegate_custody.record_start_requested", "ouroboros.review_ledger.write_record",
                   "ouroboros.review_ledger.settle_from_collected",
                   "ouroboros.tools.review_change_custody.settle_collected_attempt",
                   "ouroboros.tools.review_collection.collect_wave", "ouroboros.tools.review_collection.continue_or_repair",
                   "ouroboros.review_continuation.project_decisions", "ouroboros.review_continuation.arm",
                   "ouroboros.review_state.mark_review_attempt_paid", "ouroboros.review_cycles.note_paid_code_wave",
                   "ouroboros.review_seat_outcome.publish_seat_execution"):
        monkeypatch.setattr(target, forbidden(target))


def record_continue(canonical, predecessor, successor, *, link="valid"):
    """The owner's recorded Continue from ``predecessor`` to ``successor``, as the task store keeps it; ``link``
    ``missing`` or ``tampered`` leaves the predecessor no verifiable forward claim."""
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    write_task_result(canonical, predecessor, "completed", chat_id=7)
    write_task_result(canonical, successor, "running", chat_id=7)
    binding = {"successor_task_id": successor}
    patch_document(canonical, successor, lambda row: {**row, "metadata": {
        **(row.get("metadata") or {}), "continuation": {"predecessor_task_id": predecessor}}})
    if link != "missing":
        patch_document(canonical, predecessor, lambda row: {**row, "continued_by": {
            "successor_task_id": successor, "binding": binding,
            "binding_sha256": binding_sha(binding) if link == "valid" else "tampered", "state": "admitted"}})
