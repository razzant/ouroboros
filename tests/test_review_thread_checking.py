"""Host consumer tests for delegated reviewer threads and retained checking output.

The real session consumer, custody, checking-copy materialization and evidence
capture run here. Only the engine transport is synthetic; no native harness,
daemon, credentials or paid provider is used.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from ouroboros import claudexor_daemon
from ouroboros import review_checking as rc
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.review_execution import (
    ReviewRouteUnavailable,
    SessionInvocation,
    review_session_route,
    run_delegated_review_session,
)
from tests._plan_harness import CLEAN, _record, _slots, harness  # noqa: F401
from tests._plan_tool_calls import _call, _write
from tests._review_session_route_shared import (  # noqa: F401
    FakeGateway,
    FakeLLM,
    _agent_request,
    _agent_slot,
    _terminal_detail,
    fake_route,
)
from tests._slow_git import posix_git, slow_git  # noqa: F401
from tests._writable_review_shared import author  # noqa: F401
from tests.test_review_checking import _author_state, _git  # noqa: F401
from tests.test_review_checkout_lifecycle import ABSENT, NO_CENSUS, SETTLED, UNSETTLED, directory_source


class ThreadGateway(FakeGateway):
    """The public thread API backed by physical files in the host checking area."""

    def __init__(self):
        super().__init__()
        self.engine_version = "3.23.0"
        self.thread_requests = []
        self.turn_requests = []
        self.turns = []
        self.trust = []
        self.terminal_state = "succeeded"
        self.failure_code = "reviewer_probe_failed"
        self.expected_subject = b"A staged\n"
        self.before_turn = None
        self.handles = {}
        self.lose_start_response = False
        self.process_scope = ABSENT  # summary.processScope; an older engine omits the key

    def ensure_full_access(self, root):
        self.trust.append(root)
        return {"allowFullAccess": True}

    def create_thread(self, request, *, idempotency_key):
        self.thread_requests.append(dict(request))
        self.thread = {"id": "thread-1", "headRunId": ""}
        return {"id": "thread-1"}

    def start_thread_turn(self, thread_id, request, *, idempotency_key):
        assert thread_id == "thread-1"
        self.turn_requests.append((thread_id, dict(request), idempotency_key))
        if idempotency_key in self.handles:
            return dict(self.handles[idempotency_key])
        number = len(self.handles) + 1
        binding = self.thread_requests[0]
        if binding["access"] != "readonly":
            assert binding["workspace"] == "delegated"
            area = Path(binding["workspaceRoot"])
            assert area.is_dir() and area != Path(binding["scope"]["root"])
            assert (area / "f.txt").read_bytes() == self.expected_subject
            if self.before_turn:
                self.before_turn(area)
            (area / "reviewer-test.txt").write_bytes(f"reviewer turn {number}\n".encode())
            declared = area / rc.EVIDENCE_DIRNAME
            declared.mkdir(exist_ok=True)
            (declared / "coverage.xml").write_bytes(self.coverage(number))
            (declared / f"turn-{number}.log").write_bytes(f"terminal turn {number}\n".encode())
        run_id, turn_id = f"run-{number}", f"turn-{number}"
        self.turns.append({"id": turn_id, "runId": run_id,
                           "continuity": {"kind": "native_resume" if number > 1 else "new_session"}})
        self.thread["headRunId"] = run_id
        handle = self.handles[idempotency_key] = {"runId": run_id, "turnId": turn_id}
        if self.lose_start_response:
            self.lose_start_response = False
            raise TimeoutError("turn was accepted; response was lost")
        return dict(handle)

    @staticmethod
    def coverage(number):
        return f'<coverage turn="{number}"/>\r\n'.encode() + b"\x00\xff"

    def get_run(self, run_id, **kwargs):
        detail = super().get_run(run_id, **kwargs)
        detail["summary"]["state"] = self.terminal_state
        if self.process_scope is not ABSENT:
            detail["summary"]["processScope"] = self.process_scope
        if self.terminal_state != "succeeded":
            detail["summary"]["failure"] = {
                "code": self.failure_code, "safeMessage": "The reviewer probe failed",
            }
        return detail

    def get_thread(self, thread_id):
        assert thread_id == "thread-1"
        return {"thread": dict(self.thread), "turns": list(self.turns),
                "sessions": [{"id": "native-session-1", "harnessId": "fake-review",
                              "profileId": "", "state": "ready"}]}


@pytest.fixture
def thread_gateway(fake_route, monkeypatch):  # noqa: F811
    FakeGateway.catalog_entry["accessProfilesSupported"] = ["readonly", "workspace_write", "full"]
    gateway = ThreadGateway()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    return gateway


def _run(author, drive, source, *, operation="op-1", access="full", thread_id=None, retry_state=None, **kwargs):  # noqa: F811
    fields = dict(
        task_id="task-1", surface="plan_review", slot_id="t1", timeout_sec=60,
        session_route=review_session_route(), retry_state=retry_state if retry_state is not None else {},
        operation_id=operation, use_thread=True, thread_id=thread_id, access=access, checking_source=source,
    )
    fields.update(kwargs)
    return run_delegated_review_session(
        prompt=f"Review the frozen subject in {operation}", root=str(author), custody_drive=drive,
        invocation=SessionInvocation(**fields),
    )


def _assert_coverage(evidence, expected):
    assert evidence["status"] == "retained"
    name = f"{rc.EVIDENCE_DIRNAME}/coverage.xml"
    entry = next(row for row in evidence["named_evidence"] if row["path"] == name)
    assert entry["size"] == len(expected)
    assert entry["sha256"] == hashlib.sha256(expected).hexdigest()
    assert (Path(evidence["evidence_dir"]) / "files" / name).read_bytes() == expected


@pytest.mark.parametrize("access", ["workspace_write", "full"])
def test_successful_turns_refresh_subject_in_same_thread_and_retain_each_output(author, tmp_path, thread_gateway, access):  # noqa: F811
    """Real host functions consume settled success, capture, and refresh automatically.

    The synthetic transport exercises the canonical exact-run success boundary;
    live native adapter qualification remains a separate parent-owned check.
    """
    drive = tmp_path / "drive"
    source_a = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    before_a = _author_state(author)
    first = _run(author, drive, source_a, access=access)
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    assert area.is_dir()
    _assert_coverage(first["checking_evidence"], ThreadGateway.coverage(1))
    first_summary = (Path(first["checking_evidence"]["evidence_dir"]) / "summary.json").read_bytes()
    assert _author_state(author) == before_a

    # The author prepares a distinct staged subject and ignored input between
    # rounds. The next real host invocation refreshes the same bound root.
    (author / "f.txt").write_bytes(b"B staged\n")
    _git(author, "add", "f.txt")
    (author / "f.txt").write_bytes(b"B staged\nC unstaged\n")
    (author / ".review-drive" / "task" / "view.txt").write_bytes(b"second-round input\x00\xff")
    source_b = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    assert source_b["tree"] != source_a["tree"]
    before_b = _author_state(author)
    thread_gateway.expected_subject = b"B staged\n"
    seen_roots = []

    def inspect_refreshed_subject(current):
        seen_roots.append(current)
        assert current == area
        assert _git(current, "write-tree") == source_b["tree"]
        assert _git(current, "rev-parse", "HEAD") == source_b["parent"]
        assert (current / ".review-drive" / "task" / "view.txt").read_bytes() == b"second-round input\x00\xff"
        assert not (current / "reviewer-test.txt").exists()
        assert not (current / rc.EVIDENCE_DIRNAME / "turn-1.log").exists()

    thread_gateway.before_turn = inspect_refreshed_subject
    second = _run(author, drive, source_b, operation="op-2", access=access,
                  thread_id=first["thread_id"])
    assert seen_roots == [area]
    _assert_coverage(second["checking_evidence"], ThreadGateway.coverage(2))
    _assert_coverage(first["checking_evidence"], ThreadGateway.coverage(1))
    assert (Path(first["checking_evidence"]["evidence_dir"]) / "summary.json").read_bytes() == first_summary
    assert first["checking_evidence"]["evidence_dir"] != second["checking_evidence"]["evidence_dir"]
    for number, facts in enumerate((first, second), 1):
        saved_log = Path(facts["checking_evidence"]["evidence_dir"]) / "files" / rc.EVIDENCE_DIRNAME / f"turn-{number}.log"
        assert saved_log.read_bytes() == f"terminal turn {number}\n".encode()
    assert first["thread_id"] == second["thread_id"] == "thread-1"
    assert first["turn_id"] == "turn-1" and second["turn_id"] == "turn-2"
    assert first["thread_receipt"]["sessions"] == second["thread_receipt"]["sessions"]
    assert first["thread_receipt"]["sessions"][0]["id"] == "native-session-1"
    assert second["thread_receipt"]["continuity"] == {"kind": "native_resume"}
    assert area.is_dir() and _author_state(author) == before_b
    assert len(thread_gateway.thread_requests) == 1 and not thread_gateway.start_requests
    create = thread_gateway.thread_requests[0]
    assert create["scope"] == {"kind": "project", "root": str(author)}
    assert create["workspace"] == "delegated" and create["workspaceRoot"] == str(area)
    assert create["mode"] == "agent" and create["access"] == access
    assert thread_gateway.trust == ([str(author), str(author)] if access == "full" else [])
    assert all(request["execution"] == {"isolation": "live"} and "scope" not in request
               for _, request, _ in thread_gateway.turn_requests)


@pytest.mark.parametrize("access", ["workspace_write", "full"])
def test_directory_turns_keep_geometry_same_thread_and_frozen_evidence(tmp_path, thread_gateway, access):
    from ouroboros import delegate_custody as custody

    source_dir, drive = tmp_path / "ordinary folder", tmp_path / "drive"
    source_dir.mkdir()
    (source_dir / "f.txt").write_bytes(b"A staged\n")
    source = directory_source(source_dir, drive)
    first = _run(source_dir, drive, source, access=access)
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    receipt = Path(first["checking_evidence"]["evidence_dir"]) / "summary.json"
    preserved = receipt.read_bytes()
    assert source["kind"] == "directory" and not (area / ".git").exists()
    _assert_coverage(first["checking_evidence"], ThreadGateway.coverage(1))
    assert (source_dir / "f.txt").read_bytes() == b"A staged\n"

    (source_dir / "f.txt").write_bytes(b"B revised\n")
    thread_gateway.expected_subject = b"B revised\n"
    second_source = directory_source(source_dir, drive)
    thread_gateway.before_turn = lambda current: (
        current == area and not (current / "reviewer-test.txt").exists()
        and not (current / ".git").exists()) or pytest.fail("directory turn did not refresh its bound copy")
    second = _run(source_dir, drive, second_source, operation="op-2", access=access,
                  thread_id=first["thread_id"])
    assert first["thread_id"] == second["thread_id"] == "thread-1"
    assert second["turn_id"] == "turn-2" and len(thread_gateway.thread_requests) == 1
    assert len(thread_gateway.turn_requests) == 2 and not thread_gateway.start_requests
    for _, wire, key in thread_gateway.turn_requests:
        assert wire["execution"] == {"workspaceKind": "directory", "isolation": "live"}
        stored = custody.invocation_record(drive, key)["request"]
        assert stored["execution"] == {"workspaceKind": "directory", "isolation": "live",
                                       "delegated": True, "workspaceRoot": str(area)}
        assert stored["access"] == wire["access"] == access
    assert receipt.read_bytes() == preserved
    _assert_coverage(second["checking_evidence"], ThreadGateway.coverage(2))
    assert sorted(path.name for path in source_dir.iterdir()) == ["f.txt"]
    assert (source_dir / "f.txt").read_bytes() == b"B revised\n"


@pytest.mark.parametrize("scope", [SETTLED, UNSETTLED], ids=["settled", "unsettled"])
def test_failed_directory_turn_refreshes_after_its_capture_whatever_the_scope(tmp_path, thread_gateway, scope):
    source_dir, drive = tmp_path / "folder", tmp_path / "drive"
    source_dir.mkdir()
    (source_dir / "f.txt").write_bytes(b"A staged\n")
    source = directory_source(source_dir, drive)

    def failed_preparation(area):
        (area / ".git").mkdir()
        (area / ".git" / "index.lock").write_bytes(b"")

    thread_gateway.before_turn = failed_preparation
    thread_gateway.terminal_state = "failed"
    thread_gateway.failure_code = "workspace_unavailable"
    thread_gateway.process_scope = scope
    with pytest.raises(ClaudexorUnavailable) as caught:
        _run(source_dir, drive, source)
    assert caught.value.code == "workspace_unavailable"
    evidence = caught.value.checking_evidence
    assert evidence["status"] == "retained" and "refresh_safe" not in evidence
    captured = Path(evidence["evidence_dir"]) / "summary.json"
    preserved = captured.read_bytes()
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    assert (area / ".git" / "index.lock").is_file()  # a thread keeps its copy between turns
    thread_gateway.terminal_state = "succeeded"
    thread_gateway.before_turn = lambda current: (
        current == area and not (current / ".git").exists()
    ) or pytest.fail("refresh carried the failed preparation's synthetic Git directory")
    second = _run(source_dir, drive, source, operation="op-2", thread_id="thread-1")
    assert second["thread_id"] == "thread-1" and second["turn_id"] == "turn-2"
    assert thread_gateway.turn_requests[-1][1]["execution"]["workspaceKind"] == "directory"
    assert len(thread_gateway.turn_requests) == 2
    assert captured.read_bytes() == preserved
    assert sorted(path.name for path in source_dir.iterdir()) == ["f.txt"]


@pytest.mark.parametrize("state,failure_code", [
    ("failed", "reviewer_probe_failed"),
    ("interrupted", "reviewer_probe_failed"),
    ("interrupted", "host_restart"),
])
def test_failed_terminal_turn_keeps_named_output_and_original_error(author, tmp_path, thread_gateway, state, failure_code):  # noqa: F811
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    before = _author_state(author)
    thread_gateway.terminal_state = state
    thread_gateway.failure_code = failure_code
    with pytest.raises(ClaudexorUnavailable) as caught:
        _run(author, drive, source)
    assert caught.value.code == failure_code
    assert caught.value.delegated_run_id == "run-1"
    evidence = caught.value.checking_evidence
    _assert_coverage(evidence, ThreadGateway.coverage(1))
    assert not {"refresh_safe", "retention_reason"} & set(evidence)
    thread_gateway.terminal_state = "succeeded"
    second = _run(author, drive, source, operation="op-2", thread_id="thread-1")
    assert second["turn_id"] == "turn-2" and len(thread_gateway.turn_requests) == 2
    _assert_coverage(evidence, ThreadGateway.coverage(1))
    _assert_coverage(second["checking_evidence"], ThreadGateway.coverage(2))
    assert _author_state(author) == before


@pytest.mark.parametrize("scope", [
    ABSENT, None, {**NO_CENSUS, "coverage": "marker"},
], ids=["absent", "null", "mixed-coverage"])
def test_any_process_scope_lets_the_next_turn_refresh_the_copy(author, tmp_path, thread_gateway, scope):  # noqa: F811
    """The answer and evidence of a succeeded turn are delivered whatever process census
    the engine reports, and the next turn starts on a fresh copy (owner 1A, 2026-10-12)."""
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    before = _author_state(author)
    thread_gateway.process_scope = scope
    left_over = []
    thread_gateway.before_turn = lambda area: left_over.append((area / "reviewer-test.txt").exists())
    first = _run(author, drive, source)
    assert first["text"] == '{"findings": []}' and first["run_id"] == "run-1"
    _assert_coverage(first["checking_evidence"], ThreadGateway.coverage(1))
    assert not {"refresh_safe", "release_basis", "process_scope"} & set(first["checking_evidence"])
    second = _run(author, drive, source, operation="op-2", thread_id=first["thread_id"])
    assert second["turn_id"] == "turn-2" and left_over == [False, False], "turn 2 starts on a fresh copy"
    _assert_coverage(second["checking_evidence"], ThreadGateway.coverage(2))
    assert len(thread_gateway.turn_requests) == 2
    assert len(thread_gateway.thread_requests) == 1 and not thread_gateway.start_requests
    assert not thread_gateway.cancels and _author_state(author) == before


def test_engine_upgrade_between_turns_reuses_the_stored_receipt(author, tmp_path, thread_gateway):  # noqa: F811
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    first = _run(author, drive, source)  # an older engine: no projection
    stored = Path(first["checking_evidence"]["evidence_dir"]) / "summary.json"
    stored_bytes = stored.read_bytes()
    thread_gateway.process_scope = None  # upgraded engine: no readable scope record of run-1 or run-2
    assert rc.terminal_seat_evidence(drive, "task-1", "op-1", thread_gateway.get_run("run-1")) == first["checking_evidence"]
    assert stored.read_bytes() == stored_bytes
    second = _run(author, drive, source, operation="op-2", thread_id=first["thread_id"])
    third = _run(author, drive, source, operation="op-3", thread_id=first["thread_id"])
    assert (second["turn_id"], third["turn_id"]) == ("turn-2", "turn-3")
    assert len(thread_gateway.turn_requests) == 3 and stored.read_bytes() == stored_bytes


def test_unobserved_terminal_is_captured_by_the_next_turn(author, tmp_path, thread_gateway, monkeypatch):  # noqa: F811
    from ouroboros import review_execution as rx

    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    original_error = OSError("daemon connection lost before terminal receipt")
    real_poll, failed = rx._poll_session_terminal, []

    def lost_once(*args, **kwargs):
        if not failed:
            failed.append(True)
            raise original_error
        return real_poll(*args, **kwargs)

    monkeypatch.setattr(rx, "_poll_session_terminal", lost_once)
    with pytest.raises(OSError) as caught:
        _run(author, drive, source)
    assert caught.value is original_error
    assert not getattr(caught.value, "checking_evidence", None)
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    assert (area / rc.EVIDENCE_DIRNAME / "coverage.xml").read_bytes() == ThreadGateway.coverage(1)
    second = _run(author, drive, source, operation="op-2", thread_id="thread-1")
    assert second["turn_id"] == "turn-2" and len(thread_gateway.turn_requests) == 2
    _assert_coverage(rc._receipt(drive, "task-1", "op-1"), ThreadGateway.coverage(1))
    _assert_coverage(second["checking_evidence"], ThreadGateway.coverage(2))


def test_capture_failure_keeps_the_answer_and_does_not_block_the_thread(author, tmp_path, thread_gateway, monkeypatch):  # noqa: F811
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)

    def unavailable(*args, **kwargs):
        raise OSError("evidence volume unavailable")

    monkeypatch.setattr(rc, "_git_delta", unavailable)
    first = _run(author, drive, source)
    assert first["text"] == '{"findings": []}'
    assert first["checking_evidence"]["status"] == "capture_failed"
    assert "evidence volume unavailable" in first["checking_evidence"]["error"]
    second = _run(author, drive, source, operation="op-2", thread_id=first["thread_id"])
    assert second["turn_id"] == "turn-2" and not thread_gateway.start_requests
    assert rc._receipt(drive, "task-1", "op-1")["status"] == "capture_failed"


@pytest.mark.parametrize("ordinary_directory", [False, True], ids=["git", "directory"])
def test_lost_turn_response_rejoins_original_copy_and_invocation(author, tmp_path, thread_gateway, ordinary_directory):  # noqa: F811
    from ouroboros import delegate_custody as custody

    drive = tmp_path / "drive"
    root = tmp_path / "ordinary" if ordinary_directory else author
    if ordinary_directory:
        root.mkdir()
        (root / "f.txt").write_bytes(b"A staged\n")
    source = (directory_source(root, drive) if ordinary_directory
              else rc.freeze_checking_source(root, data_root=drive, subject=rc.SUBJECT_INDEX))
    before, retry_state = _author_state(author), {}
    thread_gateway.lose_start_response = True
    with pytest.raises(TimeoutError):
        _run(root, drive, source, retry_state=retry_state)
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    assert (area / rc.EVIDENCE_DIRNAME / "coverage.xml").read_bytes() == ThreadGateway.coverage(1)
    pending = retry_state["pending_invocation_id"]
    recorded = custody.invocation_record(drive, pending)["request"]
    facts = _run(root, drive, None, retry_state=retry_state, reconcile_only=True)
    _assert_coverage(facts["checking_evidence"], ThreadGateway.coverage(1))
    assert facts["idempotent_recovery"] and facts["run_id"] == "run-1"
    assert len(thread_gateway.thread_requests) == len(thread_gateway.turns) == 1
    assert len(thread_gateway.turn_requests) == 2
    assert [row[2] for row in thread_gateway.turn_requests] == [pending, pending]
    assert thread_gateway.turn_requests[0] == thread_gateway.turn_requests[1]
    assert custody.invocation_record(drive, pending)["request"] == recorded
    assert recorded["execution"].get("workspaceKind") == ("directory" if ordinary_directory else None)
    assert not thread_gateway.start_requests
    assert _author_state(author) == before and area.is_dir()
    if ordinary_directory:
        assert sorted(path.name for path in root.iterdir()) == ["f.txt"]
        assert (root / "f.txt").read_bytes() == b"A staged\n"


def test_a_turn_failing_before_any_start_request_keeps_its_threads_copy(author, tmp_path, thread_gateway, monkeypatch):  # noqa: F811
    """A sticky thread owns its copy (made after its trust grant): no turn's unsent failure retires it."""
    from ouroboros import review_execution

    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)

    def refuse(*_args, **_kwargs):
        raise ReviewRouteUnavailable("input too large", code="review_input_too_large")

    monkeypatch.setattr(review_execution, "prepare_review_session_request", refuse)
    with pytest.raises(ReviewRouteUnavailable) as caught:
        _run(author, drive, source)
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    assert caught.value.delegated_start_unrequested is True and not thread_gateway.turn_requests
    assert area.is_dir() and not getattr(caught.value, "checking_evidence", None)
    assert thread_gateway.trust == [str(author)]


def test_pre_floor_writable_thread_refuses_without_a_fresh_run(author, tmp_path, thread_gateway):  # noqa: F811
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    thread_gateway.engine_version = "3.22.0"
    paid = []
    with pytest.raises(ReviewRouteUnavailable) as caught:
        _run(author, drive, source, dispatch_stamp=lambda: paid.append(True))
    assert caught.value.code == "review_checking_thread_unsupported"
    assert not paid
    assert not thread_gateway.registrations and not thread_gateway.project_lookups
    assert not thread_gateway.trust
    assert not rc.seat_dir(drive, "task-1", "thread:plan_review:t1").exists()
    assert not thread_gateway.thread_requests and not thread_gateway.turn_requests
    assert not thread_gateway.start_requests


@pytest.mark.parametrize("version", ["3.22.0", "3.23.0"])
def test_plan_surface_executor_keeps_writable_thread_semantics(author, tmp_path, thread_gateway, version):  # noqa: F811
    """The caller must not silently replace sticky continuity with a fresh run."""
    from ouroboros.review_substrate import run_review_request

    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    thread_gateway.engine_version = version
    result = run_review_request(
        _agent_request(surface="plan_review", call_type="plan_review", task_id="task-1",
                       session_root=str(author), checking_source=source),
        slots=[_agent_slot(slot_id="t1", session_access="full")],
        drive_root=drive, llm=FakeLLM(),
    )
    assert not thread_gateway.start_requests
    if version == "3.23.0":
        assert len(thread_gateway.thread_requests) == len(thread_gateway.turn_requests) == 1
        assert result.actors[0]["usage"]["review_thread_id"] == "thread-1"
    else:
        assert not thread_gateway.thread_requests and not thread_gateway.turn_requests
        assert result.actors[0]["status"] != "ok"


def test_readonly_thread_keeps_legacy_binding(author, tmp_path, thread_gateway):  # noqa: F811
    thread_gateway.engine_version = "3.3.7"
    before = _author_state(author)
    first = _run(author, tmp_path / "drive", None, access="readonly")
    second = _run(author, tmp_path / "drive", None, access="readonly", operation="op-2",
                  thread_id=first["thread_id"])
    assert first["thread_id"] == second["thread_id"] == "thread-1"
    assert len(thread_gateway.thread_requests) == 1 and len(thread_gateway.turn_requests) == 2
    create = thread_gateway.thread_requests[0]
    assert create["scope"] == {"kind": "project", "root": str(author)}
    assert create["mode"] == "ask" and create["access"] == "readonly"
    assert create["workspace"] == "in_place" and "workspaceRoot" not in create
    assert all("execution" not in request for _, request, _ in thread_gateway.turn_requests)
    assert not thread_gateway.trust and not thread_gateway.start_requests
    assert not first["checking_evidence"] and not second["checking_evidence"]
    assert _author_state(author) == before


def test_directory_capture_retains_named_coverage_bytes_and_digest(tmp_path):
    source_folder, drive = tmp_path / "payload", tmp_path / "drive"
    source_folder.mkdir()
    (source_folder / "SKILL.md").write_bytes(b"original skill\n")
    source = directory_source(source_folder, drive)
    assert source["kind"] == "directory"
    area = Path(rc.prepare_seat_area(drive, "task-1", "directory-op", source))
    declared = area / rc.EVIDENCE_DIRNAME
    declared.mkdir()
    expected = b'<coverage branch-rate="0.7"/>\r\n\x00\xff'
    (declared / "coverage.xml").write_bytes(expected)
    # This test itself completed the only synchronous writer before capture.
    evidence = rc.capture_seat_evidence(drive, "task-1", "directory-op")
    _assert_coverage(evidence, expected)
    assert not area.exists()
    assert (source_folder / "SKILL.md").read_bytes() == b"original skill\n"
    assert not (source_folder / rc.EVIDENCE_DIRNAME).exists()
    saved = json.loads((Path(evidence["evidence_dir"]) / "summary.json").read_text())
    assert saved["named_evidence"] == evidence["named_evidence"]


def test_a_captured_thread_turn_keeps_its_copy_until_the_next_turn(author, tmp_path):  # noqa: F811
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    area = Path(rc.thread_seat_area(drive, "task-1", "plan_review:t1", source, operation_id="op-1"))
    declared = area / rc.EVIDENCE_DIRNAME
    declared.mkdir()
    (declared / "coverage.xml").write_bytes(ThreadGateway.coverage(1))
    evidence = rc.capture_seat_evidence(drive, "task-1", "op-1")
    _assert_coverage(evidence, ThreadGateway.coverage(1))
    assert (declared / "coverage.xml").read_bytes() == ThreadGateway.coverage(1)
    assert rc.thread_seat_area(drive, "task-1", "plan_review:t1", source, operation_id="op-2") == str(area)
    assert not declared.exists()
    saved = Path(evidence["evidence_dir"]) / "files" / rc.EVIDENCE_DIRNAME / "coverage.xml"
    assert saved.read_bytes() == ThreadGateway.coverage(1)


@posix_git
def test_a_failed_refresh_keeps_the_seats_previous_copy_and_waits_for_no_removal(
        author, tmp_path, slow_git, monkeypatch):  # noqa: F811
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    area = Path(rc.thread_seat_area(drive, "task-1", "plan_review:t1", source, operation_id="op-1"))
    (author / "f.txt").write_bytes(b"B staged\n")
    _git(author, "add", "f.txt")
    newer = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    slow_git.mode("failing")
    with monkeypatch.context() as removals:
        removals.setattr(rc, "_remove_checking_area", lambda *_a, **_k: pytest.fail("the refusal waits for no removal"))
        with pytest.raises(rc.CheckingAreaUnavailable, match="the disk said no"):
            rc.thread_seat_area(drive, "task-1", "plan_review:t1", newer, operation_id="op-2")
    assert _git(area, "write-tree") == source["tree"] and (area / "f.txt").read_bytes() == b"A staged\n"
    [unfinished] = area.parent.parent.glob(".next-*")
    slow_git.mode("plain")
    assert rc.thread_seat_area(drive, "task-1", "plan_review:t1", newer, operation_id="op-2") == str(area)
    assert _git(area, "write-tree") == newer["tree"] and unfinished.is_dir()


def test_saved_host_thread_id_resumes_when_caller_supplies_none(author, tmp_path, thread_gateway):  # noqa: F811
    """Normal success opens the next turn without an external release call."""
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    before = _author_state(author)
    first = _run(author, drive, source)
    home = rc.seat_dir(drive, "task-1", "thread:plan_review:t1")
    marker = json.loads((home / "checking.json").read_text())
    assert marker["thread_id"] == first["thread_id"] == "thread-1"
    second = _run(author, drive, source, operation="op-2")
    assert second["thread_id"] == first["thread_id"]
    assert second["turn_id"] == "turn-2"
    assert len(thread_gateway.thread_requests) == 1 and len(thread_gateway.turn_requests) == 2
    assert not thread_gateway.start_requests
    assert all(thread_id == "thread-1" for thread_id, _, _ in thread_gateway.turn_requests)
    assert thread_gateway.thread_requests[0]["workspaceRoot"] == str(home / "area.noindex")
    _assert_coverage(first["checking_evidence"], ThreadGateway.coverage(1))
    _assert_coverage(second["checking_evidence"], ThreadGateway.coverage(2))
    assert _author_state(author) == before


@pytest.mark.parametrize("supplied", ["different-thread", ""], ids=["another-thread", "explicitly-none"])
def test_mismatched_supplied_thread_id_refuses_before_refresh_or_send(author, tmp_path, thread_gateway, supplied):  # noqa: F811
    """Any supplied choice, an empty one too, must be the copy's own thread; only an omitted one follows its marker."""
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    before = _author_state(author)
    first = _run(author, drive, source)
    home = rc.seat_dir(drive, "task-1", "thread:plan_review:t1")
    area = home / "area.noindex"
    # The turn's receipt exists; an identity mismatch still prevents the refresh.
    assert first["checking_evidence"]["status"] == "retained"
    marker_before = (home / "checking.json").read_bytes()
    marker_inode = area.stat().st_ino
    paid = []
    with pytest.raises(ReviewRouteUnavailable) as caught:
        _run(author, drive, source, operation="op-2", thread_id=supplied,
             dispatch_stamp=lambda: paid.append(True))
    assert caught.value.code == "review_checking_copy_unavailable"
    assert not paid
    assert len(thread_gateway.thread_requests) == len(thread_gateway.turn_requests) == 1
    assert not thread_gateway.start_requests
    assert (home / "checking.json").read_bytes() == marker_before
    assert area.stat().st_ino == marker_inode
    assert (area / "reviewer-test.txt").read_bytes() == b"reviewer turn 1\n"
    assert (area / rc.EVIDENCE_DIRNAME / "coverage.xml").read_bytes() == ThreadGateway.coverage(1)
    _assert_coverage(first["checking_evidence"], ThreadGateway.coverage(1))
    assert _author_state(author) == before


def test_cancelled_terminal_carries_evidence_on_original_poller_timeout(author, tmp_path, thread_gateway, monkeypatch):  # noqa: F811
    from ouroboros import review_execution as rx

    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    before = _author_state(author)
    original_get, original_cancel = thread_gateway.get_run, thread_gateway.cancel_run

    def get_run(run_id, **kwargs):
        if not thread_gateway.cancels:
            thread_gateway.run_gets.append(run_id)
            return {"summary": {"state": "running"}, "lastSeq": 1}
        return original_get(run_id, **kwargs)

    def cancel_run(run_id, *, reason=""):
        receipt = original_cancel(run_id, reason=reason)
        thread_gateway.terminal_state = "cancelled"
        return receipt

    poll_errors = []
    original_poll = rx._poll_session_terminal

    def observe_poller(*args, **kwargs):
        try:
            return original_poll(*args, **kwargs)
        except TimeoutError as error:
            poll_errors.append(error)
            raise

    monkeypatch.setattr(thread_gateway, "get_run", get_run)
    monkeypatch.setattr(thread_gateway, "cancel_run", cancel_run)
    monkeypatch.setattr(rx, "_poll_session_terminal", observe_poller)
    with pytest.raises(TimeoutError, match="exceeded the slot budget") as caught:
        _run(author, drive, source, timeout_sec=0)
    assert poll_errors == [caught.value]
    assert caught.value is poll_errors[0]
    assert caught.value.delegated_run_id == "run-1"
    assert caught.value.checking_terminal_detail["summary"]["state"] == "cancelled"
    assert thread_gateway.cancels == [("run-1", "review_slot_timeout")]
    _assert_coverage(caught.value.checking_evidence, ThreadGateway.coverage(1))
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    assert (area / rc.EVIDENCE_DIRNAME / "coverage.xml").read_bytes() == ThreadGateway.coverage(1)
    assert _author_state(author) == before


@pytest.mark.skipif(os.name == "nt", reason="symlink privileges vary on Windows")
def test_completed_turn_evidence_remains_readable_when_later_area_is_replaced(author, tmp_path):  # noqa: F811
    """Collection reads the original immutable artifact without requiring its live area."""
    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    area = Path(rc.thread_seat_area(drive, "task-1", "plan_review:t1", source, operation_id="op-1"))
    declared = area / rc.EVIDENCE_DIRNAME
    declared.mkdir()
    (declared / "coverage.xml").write_bytes(b"original-turn\x00")
    original = rc.capture_seat_evidence(drive, "task-1", "op-1")
    area.rename(area.with_name("retained-away"))
    area.symlink_to(author, target_is_directory=True)
    assert rc.capture_seat_evidence(drive, "task-1", "op-1") == original
    _assert_coverage(original, b"original-turn\x00")


def test_started_writable_thread_collects_when_engine_cannot_start_new_threads(
    author, tmp_path, thread_gateway, monkeypatch,  # noqa: F811
):
    from ouroboros import review_execution

    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    state = {}
    original_poll = review_execution._poll_session_terminal
    monkeypatch.setattr(review_execution, "_poll_session_terminal", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("transport interrupted after durable run start")))
    with pytest.raises(RuntimeError, match="transport interrupted"):
        _run(author, drive, source, retry_state=state)
    assert state["delegated_run_id"] == "run-1"
    thread_gateway.engine_version = "3.22.0"
    monkeypatch.setattr(review_execution, "_poll_session_terminal", original_poll)
    result = _run(author, drive, source, retry_state=state)
    assert result["idempotent_recovery"] and result["run_id"] == "run-1"
    _assert_coverage(result["checking_evidence"], ThreadGateway.coverage(1))
    assert len(thread_gateway.thread_requests) == len(thread_gateway.turn_requests) == 1
    assert not thread_gateway.start_requests


@pytest.mark.parametrize("access", ["readonly", "full"])
def test_writable_plan_seat_packet_keeps_the_snapshot_source_rule(author, tmp_path, thread_gateway, access):  # noqa: F811
    """Technical access widens what a seat may run in its copy, never what it may read.

    The actual thread turn of a plan seat carries the plan runtime's shared-snapshot
    task text; a writable seat's checking-copy instructions restate that rule instead of
    a bare 'retrieve the evidence yourself', while a read-only seat keeps its legacy
    read-only role. Whether a live harness can resolve each named source from its copy
    is a native qualification, not shown by this synthetic transport."""
    from ouroboros.review_substrate import run_review_request
    from ouroboros.tools.plan_review_runtime import _session_task_text

    drive = tmp_path / "drive"
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX) if access != "readonly" else None
    task = _session_task_text("PLAN REVIEW SYSTEM", "EVIDENCE (redacted): owner said [REDACTED]", str(author))
    result = run_review_request(
        _agent_request(surface="plan_review", call_type="plan_review", task_id="task-1",
                       session_root=str(author), checking_source=source, session_task=task),
        slots=[_agent_slot(slot_id="t1", session_access=access)], drive_root=drive, llm=FakeLLM(),
    )
    assert result.actors[0]["usage"]["review_thread_id"] == "thread-1"
    [(_thread, turn, _key)] = thread_gateway.turn_requests
    assert "the same bytes every reviewer sees" in turn["prompt"]
    assert "owner said [REDACTED]" in turn["prompt"]
    if access == "readonly":
        assert turn["instructions"].startswith("You are a delegated read-only REVIEWER session.")
        assert "CHECKING COPY" not in turn["instructions"]
    else:
        assert "CHECKING COPY" in turn["instructions"]
        assert "never the raw evidence locators it withholds" in turn["instructions"]
        assert "not an OS sandbox" in turn["instructions"]


class _SourceNamingThreads(ThreadGateway):
    """A thread engine whose scoped trust answer names its source (claudexor#772, from 5.1.0). ``bind``: its thread
    record keeps the binding the thread was created with (Claudexor's projection); else one that names none."""

    trust_source_named = True

    def __init__(self, bind):
        super().__init__()
        self.engine_version, self.bind = "5.1.0", bind

    def ensure_full_access(self, root, *, temporary=False):
        self.trust.append((root, temporary))
        return {"allowFullAccess": True}

    def create_thread(self, request, *, idempotency_key):
        created = super().create_thread(request, idempotency_key=idempotency_key)
        if self.bind:
            self.thread.update(repoRoot=request["scope"]["root"], workspaceMode=request["workspace"],
                               workspaceRoot=request.get("workspaceRoot"))
        return created


@pytest.mark.parametrize("bind, temporary, reads", [
    (True, True, [True, True]),  # a new thread is made delegated; the reused one's own record still binds it
    (False, True, [True]),  # a reused thread whose record proves no binding: refused, nothing granted or sent
    (True, False, [False, True]),  # the owner's own folder keeps its first grant; the reused turn only reads
], ids=["bound", "unproven-reuse", "ordinary"])
def test_a_writable_thread_seat_only_reads_the_trust_of_its_temporary_scope(
    author, tmp_path, fake_route, monkeypatch, bind, temporary, reads,  # noqa: F811
):
    monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
    gateway = _SourceNamingThreads(bind)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    drive = tmp_path / "drive"
    if temporary:  # a folder in a task's own drive is one this installation made
        (drive / "task_drives" / "task-1").mkdir(parents=True)
        author = author.rename(drive / "task_drives" / "task-1" / "author")
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    first = _run(author, drive, source)
    if bind:
        assert _run(author, drive, source, operation="op-2", thread_id=first["thread_id"])["thread_id"] == "thread-1"
    else:
        with pytest.raises(ClaudexorUnavailable) as refused:
            _run(author, drive, source, operation="op-2", thread_id=first["thread_id"])
        assert refused.value.code == "thread_binding_unproven"
    assert first["thread_id"] == "thread-1" and len(gateway.thread_requests) == 1
    assert gateway.trust == [(str(author), read) for read in reads] and len(gateway.turn_requests) == len(reads)


@pytest.mark.parametrize("change", ["legacy", "rebound", "garbled"])
def test_a_turn_prepares_only_the_copy_its_checked_binding_names(author, tmp_path, fake_route,  # noqa: F811
                                                                 monkeypatch, change):
    """On a folder this installation made, a bound thread's own record proves its copy and the scope's trust is only
    read before the seat lock; under it, the turn refreshes only the copy its marker records and its caller read: an
    older-named copy beside it, a marker another writer rebound since, or a marker that is no object refuses typed
    before any capture, refresh or send."""
    monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
    gateway, drive = _SourceNamingThreads(True), tmp_path / "drive"
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    (drive / "task_drives" / "task-1").mkdir(parents=True)
    author = author.rename(drive / "task_drives" / "task-1" / "author")
    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    first = _run(author, drive, source)
    home = rc.seat_dir(drive, "task-1", "thread:plan_review:t1")
    area, legacy, marker = home / "area.noindex", home / "area", json.loads((home / "checking.json").read_text())
    expected = {**marker, "thread_id": "thread-2"} if change == "rebound" else [] if change == "garbled" else marker
    if change == "legacy":  # the name `unindexed` prefers whenever it exists
        legacy.mkdir()
        (legacy / "f.txt").write_bytes(b"not this thread's copy\n")
    elif change == "rebound":  # another writer, after session_checking read the marker and before its lock
        read = gateway.ensure_full_access

        def rebind(root, **kwargs):  # the trust read runs between the two
            (home / "checking.json").write_text(json.dumps(expected), encoding="utf-8")
            return read(root, **kwargs)
        gateway.ensure_full_access = rebind
    else:  # no thread can be named from it, so the caller supplies none
        (home / "checking.json").write_text("[]", encoding="utf-8")
    inode, paid = area.stat().st_ino, []
    with pytest.raises(ReviewRouteUnavailable) as caught:
        _run(author, drive, source, operation="op-2", thread_id="" if change == "garbled" else first["thread_id"],
             dispatch_stamp=lambda: paid.append(True))
    assert caught.value.code == "review_checking_copy_unavailable" and not paid
    assert gateway.trust == [(str(author), True)] * 2  # each read before its lock, never granted
    assert len(gateway.thread_requests) == len(gateway.turn_requests) == 1
    assert json.loads((home / "checking.json").read_text()) == expected
    assert not (rc.seat_dir(drive, "task-1", "op-2") / "checking.json").exists()
    assert area.stat().st_ino == inode and (area / "reviewer-test.txt").read_bytes() == b"reviewer turn 1\n"
    assert (area / rc.EVIDENCE_DIRNAME / "coverage.xml").read_bytes() == ThreadGateway.coverage(1)
    assert change != "legacy" or (legacy / "f.txt").read_bytes() == b"not this thread's copy\n"


@pytest.mark.parametrize("control", ["", "rebound", "denied"], ids=["continues", "rebound", "denied"])
@pytest.mark.parametrize("first_temporary", [False, True], ids=["to-candidate", "to-ordinary"])
def test_a_plan_thread_checks_its_creation_scope_when_the_subject_changes(
    author, tmp_path, fake_route, monkeypatch, control, first_temporary,  # noqa: F811
):
    """The thread and checking copy stay when the subject switches between an ordinary repo and a body candidate.
    The creation and current scopes are read without grants. A lost binding or a new denial on the creation scope
    refuses before refresh, another trust operation or a new turn, including on return to the ordinary repo."""
    monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
    gateway, drive = _SourceNamingThreads(True), tmp_path / "drive"
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    if first_temporary:
        (drive / "task_drives" / "task-1").mkdir(parents=True)
        author = author.rename(drive / "task_drives" / "task-1" / "author")
    first = _run(author, drive, rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX))
    area = rc.seat_dir(drive, "task-1", "thread:plan_review:t1") / "area.noindex"
    candidate = tmp_path / "ordinary" if first_temporary else drive / "task_drives" / "task-1" / "candidate"
    candidate.parent.mkdir(parents=True, exist_ok=True)
    _git(tmp_path, "clone", "-q", str(author), str(candidate))
    (candidate / "f.txt").write_bytes(b"B staged\n")
    _git(candidate, "add", "f.txt")
    source = rc.freeze_checking_source(candidate, data_root=drive, subject=rc.SUBJECT_INDEX)
    gateway.expected_subject = b"B staged\n"
    if control == "rebound":  # the engine's record now binds another copy
        gateway.thread["workspaceRoot"] = str(tmp_path / "another-copy")
    elif control == "denied":
        read = gateway.ensure_full_access

        def denied_on_the_first_scope(root, *, temporary=False):
            read(root, temporary=temporary)
            if root == str(author):
                raise ClaudexorUnavailable("trust_full_access_required", "denied since", status_code=403)
            return {"allowFullAccess": True}
        gateway.ensure_full_access = denied_on_the_first_scope
    reads = [] if control == "rebound" else [(str(author), True)]
    if not control:
        reads.append((str(candidate), True))
    if control:
        with pytest.raises(ClaudexorUnavailable) as refused:
            _run(candidate, drive, source, operation="op-2", thread_id=first["thread_id"])
        code = {"rebound": "thread_binding_unproven", "denied": "trust_full_access_required"}[control]
        assert refused.value.code == code
        assert len(gateway.turn_requests) == 1 and (area / "f.txt").read_bytes() == b"A staged\n"  # nothing refreshed
    else:
        second = _run(candidate, drive, source, operation="op-2", thread_id=first["thread_id"])
        assert (second["thread_id"], second["turn_id"]) == ("thread-1", "turn-2") and len(gateway.turn_requests) == 2
        _assert_coverage(second["checking_evidence"], ThreadGateway.coverage(2))
        assert (area / "f.txt").read_bytes() == b"B staged\n"  # the same copy, refreshed from the candidate
    assert gateway.trust == [(str(author), first_temporary), *reads]
    assert len(gateway.thread_requests) == 1 and gateway.thread_requests[0]["scope"]["root"] == str(author)


class _PlanThreadGateway(FakeGateway):
    """Record actual coordinator sends. A repeated thread-create key returns its original thread."""

    def __init__(self):
        super().__init__()
        self.engine_version = "3.23.0"
        self.created, self.bindings, self.turns = [], {}, []
        self.thread_reads_unavailable = False

    def create_thread(self, request, *, idempotency_key):
        self.created.append(idempotency_key)
        if idempotency_key not in self.bindings:
            self.bindings[idempotency_key] = (f"thread-{len(self.bindings) + 1}", dict(request))
        return {"id": self.bindings[idempotency_key][0]}

    def start_thread_turn(self, thread_id, request, *, idempotency_key):
        binding = next(row for thread, row in self.bindings.values() if thread == thread_id)
        root = Path(binding.get("workspaceRoot") or binding["scope"]["root"])
        subject = (root / "notes.md").read_bytes()
        run = f"run-{len(self.turns) + 1}"
        self.turns.append((thread_id, run, str(idempotency_key), dict(request), root, subject))
        return {"runId": run, "turnId": f"turn-{run}"}

    def get_run(self, run_id, **_kw):
        assert any(turn[1] == run_id for turn in self.turns)
        return {**_terminal_detail(CLEAN), "runId": run_id}

    def get_thread(self, thread_id):
        if self.thread_reads_unavailable:
            raise OSError("Only the thread read lost its connection")
        turns = [{"id": f"turn-{run}", "runId": run} for thread, run, *_ in self.turns if thread == thread_id]
        return {"thread": {"id": thread_id, "headRunId": turns[-1]["runId"]}, "turns": turns}


@pytest.mark.parametrize("first_access,next_access,recover,marker_read_fails", [
    ("workspace_write", "workspace_write", False, False),
    ("workspace_write", "workspace_write", True, False),
    ("readonly", "workspace_write", False, False),
    ("workspace_write", "readonly", False, False),
    ("readonly", "readonly", True, False),
    ("workspace_write", "workspace_write", False, True),
    ("workspace_write", "readonly", False, True),
], ids=["confirmed-copy", "recovered-copy", "reader-to-writer", "writer-to-reader", "unverified-reader",
        "transient-marker-read", "writer-to-reader-transient-marker-read"])
def test_plan_next_ask_sends_to_the_thread_its_record_names(
    harness, fake_route, monkeypatch, first_access, next_access, recover, marker_read_fails,  # noqa: F811
):
    """Exercise both asks through Plan, the substrate, and the checking copy; assert the wire and the row together."""
    from ouroboros import process_custody, review_custody, review_execution
    from ouroboros.delegate_custody import invocation_record

    gateway = _PlanThreadGateway()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: gateway)
    # A Plan Git subject puts the exact snapshot in the checking copy; a plain
    # folder is read in place and intentionally leaves that copy empty.
    _git(harness.workspace, "init", "-q")
    _git(harness.workspace, "add", "notes.md")
    _git(harness.workspace, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "First subject")
    slot, = _slots(("t1", "fake-review=fake-small", "session"))
    slot = replace(slot, session_target="fake-review=fake-small", session_access=first_access)
    harness.state["slots"] = [slot]
    ctx = harness.make_ctx()
    ctx._plan_wait_for_seats = True

    def seat(i):
        return _record(harness)["asks"][i]["participants"][0]

    if recover:
        class WorkerLost(BaseException):
            pass

        def lose_observation(*_args, **_kwargs):
            raise WorkerLost

        def lose_before_barrier(*, slots, run_slot, **_kwargs):
            run_slot(slots[0], "first-plan-operation", {}, None, None)
            pytest.fail("the worker did not stop")

        with monkeypatch.context() as lost:
            lost.setattr(review_custody, "run_custodied_review_slots", lose_before_barrier)
            lost.setattr(review_execution, "_poll_session_terminal", lose_observation)
            with pytest.raises(WorkerLost):
                _write(ctx, ask=["t1"])
        assert seat(0)["status"] == "pending" and seat(0)["pending_invocation_id"]
        monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: "restarted body")
        gateway.thread_reads_unavailable = True
        cold = harness.make_ctx()
        cold.task_attempt = 2
        _call(cold)  # free collection of the actual started run, with only its thread receipt unavailable
        gateway.thread_reads_unavailable = False
        ctx = cold
        ctx._plan_wait_for_seats = True
    else:
        _write(ctx, ask=["t1"])
    assert len(gateway.turns) == 1 and seat(0)["status"] == "answered", seat(0)
    assert seat(0)["review_thread_id"] == ("" if recover else "thread-1")
    if recover:
        receipt = seat(0)["review_thread_receipt"]
        assert (receipt["prior_thread_id"], receipt["status"]) == ("thread-1", "unavailable")

    if marker_read_fails:
        from ouroboros.delegate_custody import custody_root
        from ouroboros.tools import plan_ask

        marker = rc.seat_dir(custody_root(ctx), ctx.task_id, "thread:plan_review:t1") / "checking.json"
        marker_before = marker.read_bytes()
        assert json.loads(marker_before)["thread_id"] == "thread-1"
        read_text, prepare_ask = Path.read_text, plan_ask.prepare_ask
        failed_reads = []

        def fail_first_marker_read(path, *args, **kw):
            if path == marker and not failed_reads:
                failed_reads.append(path)
                raise OSError("Transient checking marker read failure")
            return read_text(path, *args, **kw)

        def prepare_with_marker_fault(*args, **kw):
            with monkeypatch.context() as preparing:
                preparing.setattr(Path, "read_text", fail_first_marker_read)
                return prepare_ask(*args, **kw)

        monkeypatch.setattr(plan_ask, "prepare_ask", prepare_with_marker_fault)

    (harness.workspace / "notes.md").write_bytes(b"second subject\n")
    harness.state["slots"] = [replace(slot, session_access=next_access)]
    _call(ctx, ask=["t1"], message="Please reconsider the revised subject.")

    again = seat(1)
    if marker_read_fails:
        assert failed_reads == [marker]
    if marker_read_fails and next_access == "workspace_write":  # a reader's last row already names its writer
        assert (again["continued"], again["continued_thread"]) == (False, "")
        assert len(gateway.created) == len(gateway.turns) == 1 and not gateway.start_requests, again
        assert (again["status"], again["failure_code"], again["dispatched"]) == (
            "not_dispatched", "review_checking_copy_unavailable", False)
        assert marker.read_bytes() == marker_before
        area, first_subject = gateway.turns[0][4:]
        assert (area / "notes.md").read_bytes() == first_subject == b"deck notes\n"
        assert (harness.workspace / "notes.md").read_bytes() == b"second subject\n"
        return
    # A named continuation and a returned thread receipt are different. A readonly create
    # with no verified prior thread can return the same id without the ask claiming it continued.
    expected_thread = "thread-2" if first_access != next_access else "thread-1"
    chosen = "thread-1" if first_access == next_access == "workspace_write" else ""
    assert len(gateway.turns) == 2 and not gateway.start_requests, again
    first_turn, second_turn = gateway.turns
    thread, run, token, request, root, subject = second_turn
    assert (thread, run, request["access"], subject) == (expected_thread, "run-2", next_access, b"second subject\n")
    assert token != first_turn[2] and "reconsider the revised subject" in request["prompt"]
    assert ("Looks sound to me." in request["prompt"]) == (not chosen)  # its last answer, told again unless its thread holds it
    attempt = invocation_record(harness.drive, token)
    assert attempt["run_id"] == run and attempt["request"]["_thread_id"] == thread
    assert (again["status"], again["continued"], again["continued_thread"]) == ("answered", bool(chosen), chosen)
    assert (again["review_thread_id"], again["review_turn_id"]) == (thread, f"turn-{run}")
    if chosen:
        assert len(gateway.created) == 1 and root == first_turn[4] and root != harness.workspace
        assert not again.get("thread_gap")
    else:
        assert len(gateway.created) == 2
        gap = again["thread_gap"]
        assert (gap["prior_thread_id"], gap["status"]) == ("thread-1", "unavailable" if recover else "unsupported")
        assert gap["reason"]
        assert (gateway.created[0] == gateway.created[1]) is recover
        assert (root == harness.workspace) is (next_access == "readonly")  # a reader reads the live project, not a copy
    assert (harness.workspace / "notes.md").read_bytes() == b"second subject\n"


@pytest.mark.parametrize("frozen,marker,continues", [
    ({"session_access": "workspace_write"}, None, False),
    ({"session_access": "full"}, '{"thread_id": "thread-2"}', False),
    ({"session_access": "readonly"}, "{", True),
    ({}, None, True),
    ({}, '{"thread_id": "thread-1"}', False),
], ids=["writer-no-marker", "writer-copy-rebound", "reader-damaged-marker", "unrecorded-no-marker", "unrecorded-bound"])
def test_a_reader_never_enters_the_thread_its_last_answer_wrote_in(tmp_path, frozen, marker, continues):
    """The access the last answer's row froze decides, whatever became of the copy's marker: a reader's own thread goes
    on. A row recorded without that access leaves the question to the marker."""
    home = rc.seat_dir(tmp_path, "task-1", "thread:plan_review:t1")
    if marker is not None:
        home.mkdir(parents=True)
        (home / "checking.json").write_text(marker, encoding="utf-8")
    reader = _agent_slot(slot_id="t1", session_access="readonly")
    answered = {"review_thread_id": "thread-1", "slot": frozen}
    left = {"prior_thread_id": "thread-1", "status": "unsupported", "reason": "thread_bound_to_checking_copy"}
    assert rc.next_turn_thread(tmp_path, "task-1", "plan_review", reader, answered) == (
        ("thread-1", {}) if continues else ("", left))
