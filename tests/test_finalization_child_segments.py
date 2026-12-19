"""A delivered answer lists its direct children once per wait-free finalization segment (#1528).

The real final-answer gate (``loop.run_llm_loop`` -> ``loop_delivery._no_tool_final_answer``) runs a scripted model
over one parent with four dispositioned children. ``task_status.select_lineage`` runs once per real listing and
``task_custody.store_artifact_view`` once per materialized child. A child change at a boundary between segments
(the services' stop, the result review, admission's drain) or inside one reaches the delivery decision before the
answer leaves; a content-only change without registration keeps the child's identity and delivers. A round that
retains no answer reads no child result, however many children there are.
"""
from __future__ import annotations

import contextlib
import json
import queue

import pytest

CHILDREN = ("child1", "child2", "child3", "child4")


def _child(root, task_id):
    from ouroboros.artifacts import (_register_task_artifact_records, artifact_record, store_task_artifact_bytes,
                                     task_artifact_dir_path)
    from ouroboros.task_results import write_task_result

    store = task_artifact_dir_path(root, task_id, create=True)
    report = store_task_artifact_bytes(root, task_id, "report.md", f"report of {task_id}".encode())
    (store / "notes.md").write_bytes(b"registered notes v1")
    _register_task_artifact_records(store, [artifact_record(store / "notes.md")])
    (store / "scratch.txt").write_bytes(b"unregistered scratch")
    write_task_result(root, task_id, "completed", parent_task_id="parent1", root_task_id="parent1",
                      delegation_role="subagent", result=f"result of {task_id}", artifact_status="ready",
                      artifacts=[{"kind": "report", "name": "report.md", "path": str(store / "report.md"),
                                  "sha256": report["sha256"]}])
    return store


def _dispose(root, task_id):
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.task_tree_ledger import tree_ledger_append
    from ouroboros.tools.join_ledger import _child_result_sha256

    row = load_effective_task_result(root, task_id)
    written = tree_ledger_append("parent1", "decision", "the parent consumed the handoff", task_id="parent1",
                                 role="orchestrator", payload={"type": "child_result_disposition",
                                                               "child_task_id": task_id, "disposition": "integrated",
                                                               "child_result_sha256": _child_result_sha256(row)},
                                 allow_child_result_disposition=True, data_root=root)
    assert written.startswith("OK:"), written


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    stores = {task_id: _child(root, task_id) for task_id in CHILDREN}
    for task_id in CHILDREN:
        _dispose(root, task_id)
    return root, stores


class Listings:
    """Count the real listings and artifact views; every wrapper returns what the reader returned."""

    def __init__(self, monkeypatch):
        from ouroboros import finalization_timing, task_custody, task_status

        self.rows, self.views = [], 0
        real_select, real_view = task_status.select_lineage, task_custody.store_artifact_view

        def select(*args, **kwargs):
            self.rows.append({"pass": finalization_timing._FINALIZATION_CHILDREN.get(),
                              "direct": kwargs.get("direct_only")})
            return real_select(*args, **kwargs)

        def view(*args, **kwargs):
            self.views += 1
            return real_view(*args, **kwargs)

        monkeypatch.setattr(task_status, "select_lineage", select)
        monkeypatch.setattr(task_custody, "store_artifact_view", view)

    def passes(self):
        seen = []
        for row in self.rows:
            if row["pass"] is not None and not any(row["pass"] is known for known in seen):
                seen.append(row["pass"])
        return seen


def _finish(answer):
    return {"content": None, "tool_calls": [{"id": "finish-selection", "type": "function", "function": {
        "name": "finish_task", "arguments": json.dumps({"action": "finish", "answer": answer})}}]}


def run_gate(root, monkeypatch, answers, *, admission=False, on_call=lambda: None):
    import ouroboros.loop as loop
    from ouroboros import finalization_timing
    from ouroboros.tools.registry import ToolRegistry

    calls, script = [], iter(answers)

    class FakeLLM:
        def default_model(self):
            return "test-model"

    def fake_call(_llm, request_messages, *_args, **_kwargs):
        calls.append(len(request_messages))
        on_call()
        finalization_timing.mark_last_answer({})
        answer = next(script)
        return ({"role": "assistant", **answer} if isinstance(answer, dict)
                else {"role": "assistant", "content": answer}), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry._ctx.task_id = "parent1"
    registry._ctx._owner_directives = []
    registry._ctx.task_metadata = {"budget_drive_root": str(root), "root_task_id": "parent1"}
    if admission:  # the ordinary close: admission's lock, then one drain before the last decision
        import threading
        from types import SimpleNamespace

        registry._ctx.owner_message_admission_lock = threading.Lock()
        registry._ctx.owner_message_admission_agent = SimpleNamespace(
            _busy=True, _current_task_id="parent1", _accepting_owner_messages=True)
    result, usage, trace = loop.run_llm_loop(
        messages=[{"role": "user", "content": "do the work"}], tools=registry, llm=FakeLLM(), drive_logs=root,
        emit_progress=lambda *_a, **_k: None, incoming_messages=queue.Queue(), task_id="parent1", drive_root=root)
    return {"result": result, "usage": usage, "trace": trace, "model_calls": len(calls), "candidate": trace.get("delivery_candidate") or {},
            "dispositions": trace.get("child_result_dispositions")}


def _holds(monkeypatch):
    from ouroboros import loop_delivery

    seen, real = [], loop_delivery.observe_completion_hold

    def observe(tools, ctx, origin, reason, subreason=""):
        seen.append(reason)
        return real(tools, ctx, origin, reason, subreason)

    monkeypatch.setattr(loop_delivery, "observe_completion_hold", observe)
    return seen


def test_a_delivered_answer_lists_its_children_once_per_segment(tree, monkeypatch):
    from ouroboros import loop_delivery

    root, _stores = tree
    listings = Listings(monkeypatch)
    scoped = run_gate(root, monkeypatch, ["Final answer."])
    scoped_rows, scoped_views, passes = list(listings.rows), listings.views, listings.passes()
    assert scoped["result"] == "Final answer." and scoped["model_calls"] == 1
    # Candidate/gates, post-service reducers and the distinct fresh final check each share their listing.
    assert [sum(row["pass"] is known for row in scoped_rows) for known in passes] == [1, 1, 1]
    assert all(row["direct"] is True for row in scoped_rows if row["pass"] is not None), "a direct read stays direct"

    listings.rows.clear()
    listings.views = 0
    with monkeypatch.context() as patch:  # the same answer with every reader listing for itself
        patch.setattr(loop_delivery, "finalization_child_scope", contextlib.nullcontext)
        unscoped = run_gate(root, monkeypatch, ["Final answer."])
    assert not listings.passes()
    assert unscoped["result"] == scoped["result"]
    keep = ("content_sha256", "evidence_fingerprint", "subject_sha256", "evidence_current", "degraded")
    assert {key: unscoped["candidate"].get(key) for key in keep} == {key: scoped["candidate"].get(key) for key in keep}
    assert scoped["candidate"]["evidence_current"] is True
    assert unscoped["dispositions"] == scoped["dispositions"]
    assert len(scoped_rows) < len(listings.rows) and scoped_views < listings.views, (
        len(scoped_rows), len(listings.rows), scoped_views, listings.views)


def _change(root, stores, kind):
    from ouroboros.artifacts import _register_task_artifact_records, artifact_record
    from ouroboros.task_results import write_task_result

    store = stores["child1"]
    if kind == "registration":
        (store / "notes.md").write_bytes(b"registered notes v2, registered again")
        _register_task_artifact_records(store, [artifact_record(store / "notes.md")])
    elif kind == "status":
        write_task_result(root, "child1", "completed", artifact_status="failed")
    elif kind == "late_output":
        (store / "late-output.txt").write_bytes(b"a late output after the terminal row")
    elif kind == "deletion":
        (store / "scratch.txt").unlink()
    elif kind == "content_only":
        (store / "notes.md").write_bytes(b"registered notes, rewritten without registration")
        return
    _dispose(root, "child1")  # the parent's disposition stays current: only the evidence moved


def _inject_once(monkeypatch, owner, name, act, *, after=False, when=lambda *a, **k: True):
    real, done = getattr(owner, name), []

    def wrapper(*args, **kwargs):
        if done or not when(*args, **kwargs):
            return real(*args, **kwargs)
        done.append(True)
        if after:
            result = real(*args, **kwargs)
            act()
            return result
        act()
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapper)
    return done


@pytest.mark.parametrize("boundary,kind", [
    ("services", "registration"), ("review", "status"), ("drain", "late_output"), ("services", "deletion"),
    ("pause_return", "status"),
    ("inside_first_segment", "status"),
    ("last_projection", "status"), ("last_projection", "registration"),
    ("last_projection", "late_output"), ("last_projection", "deletion"),
])
def test_a_child_change_between_or_inside_segments_holds_the_retained_answer(tree, monkeypatch, boundary, kind):
    import ouroboros.loop as loop
    from ouroboros.tools import review_result
    from ouroboros.tools.join_ledger import _child_result_sha256, _load_direct_child_results

    root, stores = tree
    holds = _holds(monkeypatch)
    before = {row["task_id"]: _child_result_sha256(row) for row in _load_direct_child_results(root, "parent1", "parent1")}
    seen_inside = []

    def act():
        _change(root, stores, kind)
        if boundary == "inside_first_segment":  # this pass's projection still answers the earlier listing
            seen_inside.append({row["task_id"]: _child_result_sha256(row)
                                for row in _load_direct_child_results(root, "parent1", "parent1")})

    if boundary == "services":
        done = _inject_once(monkeypatch, loop, "_finalize_task_services", act)
    elif boundary == "review":
        done = _inject_once(monkeypatch, review_result, "result_review_at_delivery", act)
    elif boundary == "drain":
        done = _inject_once(monkeypatch, loop, "_drain_incoming_messages", act,  # the final close's drain only
                            when=lambda *a, **k: getattr(getattr(k.get("owner_ctx"), "owner_message_admission_agent",
                                                                 None), "_accepting_owner_messages", True) is False)
    elif boundary == "pause_return":
        from ouroboros import delegate_resume

        # Evidence can change beside a selected answer while it is parked, even without an owner's new words.
        done = _inject_once(monkeypatch, delegate_resume, "selected_answer_context", act, after=True)
    elif boundary == "last_projection":
        projections = []

        def pre_review_projection(*args, **kwargs):
            projections.append(True)
            # The last pre-delivery projection, before the independent check that now owns the published projection.
            return len(projections) == 2

        done = _inject_once(monkeypatch, loop, "_project_child_result_dispositions", act,
                            after=True, when=pre_review_projection)
    else:  # the finish door's last check inside the first segment
        done = _inject_once(monkeypatch, loop, "_maybe_inject_finalization_nudges", act, after=True)
    gate = run_gate(root, monkeypatch, ["First answer.", _finish("Second answer.")], admission=boundary == "drain")
    after = {row["task_id"]: _child_result_sha256(row) for row in _load_direct_child_results(root, "parent1", "parent1")}
    assert done and after["child1"] != before["child1"], "the change moved the child's identity"
    if boundary == "inside_first_segment":
        assert seen_inside == [before], "inside a segment its one listing answers"
    assert "evidence_changed" in holds, holds
    assert gate["result"] == "Second answer." and gate["model_calls"] == 2
    assert gate["candidate"]["evidence_current"] is True


def test_delivery_uses_the_final_read_for_the_exact_deferred_result(tree, monkeypatch):
    """An intervening read error cannot replace the final check's known decision with 'undecided'."""
    from ouroboros import loop, task_tree_ledger
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.tools.review_result import _bind_review_run
    from tests._delivery_candidate_shared import write_confirmed_disposition_fixture

    root, _ = tree
    child = write_confirmed_disposition_fixture(root, disposition="deferred", rationale="Still owed.")
    observed_hash = child["child_result_disposition_sha256"]
    project, read = loop._project_child_result_dispositions, task_tree_ledger.child_result_disposition_row
    projections = []

    def fail_one(*args, **kwargs):
        if args[2] == "child1":
            raise OSError("temporary ledger read error")
        return read(*args, **kwargs)

    def project_at_delivery(ctx, trace):
        projections.append(True)
        if len(projections) == 3:
            with monkeypatch.context() as patch:
                patch.setattr(task_tree_ledger, "child_result_disposition_row", fail_one)
                return project(ctx, trace)
        return project(ctx, trace)

    def review(_ctx, _answer, trace, _hold):
        _bind_review_run(trace, {"record_id": "reviewed", "verdict": {"aggregate": "PASS"}}, "a" * 64, "advisory")
        return False

    monkeypatch.setattr(loop, "_project_child_result_dispositions", project_at_delivery)
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", review)
    gate = run_gate(root, monkeypatch, ["Final answer."])
    assert len(projections) == 3 and gate["model_calls"] == 1
    assert gate["candidate"]["evidence_current"] is True
    assert {"child_task_id": "child1", "disposition": "deferred", "child_result_sha256": observed_hash} in gate["dispositions"]["current"]
    assert gate["dispositions"]["deferred_count"] == 1 and "unavailable" not in gate["dispositions"]
    outcome = derive_loop_outcome(gate["result"], gate["usage"], gate["trace"])
    assert outcome["outcome_axes"]["objective"]["status"] == "best_effort"
    assert gate["usage"]["terminal_host_notice"].count("DEFERRED CHILD RESULTS: child1") == 1
    assert gate["result"] == "Final answer."


@pytest.mark.parametrize("change", ["none", "child", "receipt", "recover", "late_gap"])
def test_partial_evidence_at_the_finish_boundary_compares_the_observed_facts(tree, monkeypatch, change):
    from ouroboros import loop, loop_delivery, task_tree_ledger
    from ouroboros.outcome_receipt_store import append_verification_receipt

    root, stores = tree
    listings, holds = Listings(monkeypatch), _holds(monkeypatch)
    snapshots, gap_reads = [], []
    read = task_tree_ledger.child_result_disposition_row

    def disposition(*args, **kwargs):
        gap = bool(snapshots) if change == "late_gap" else not (snapshots and change == "recover")
        if args[2] == "child2" and gap:
            gap_reads.append(True)
            raise OSError("decision for child2 unavailable")
        return read(*args, **kwargs)

    def review(ctx, _content, trace, _hold):
        if not snapshots:
            snapshots.append((ctx._delivery_candidate, trace["delivery_candidate"].copy(), ctx))
            if change == "child":
                _change(root, stores, "registration")
            elif change == "receipt":
                assert append_verification_receipt(root, "parent1", {"status": "pass", "returncode": 0,
                    "contract_kind": "explicit_command", "check": "synthetic check", "ts": "2026-12-18T00:00:00Z"})
        return False

    monkeypatch.setattr(task_tree_ledger, "child_result_disposition_row", disposition)
    monkeypatch.setattr(loop, "_compute_subagent_handoff", lambda *_a, **_k: "")
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_a, **_k: False)
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", review)
    gate = run_gate(root, monkeypatch, ["First answer.", _finish("Revised answer.")])
    prior, old, tool_ctx = snapshots[0]
    assert gap_reads and prior.full_text == "First answer." and prior.evidence_fingerprint == old["evidence_fingerprint"]
    assert old["evidence_fingerprint"] and old["evidence_current"] is (change == "late_gap")
    assert bool(old["subject_sha256"]) is (change == "late_gap")
    assert old["acceptance_binding"]["authoritative"] is False
    assert all(sum(row["pass"] is scope for row in listings.rows) == 1 for scope in listings.passes())
    if change == "none":
        assert not holds and gate["model_calls"] == 1 and gate["result"] == "First answer."
        assert gate["candidate"]["evidence_fingerprint"] == old["evidence_fingerprint"]
    else:
        assert holds == ["evidence_changed"] and gate["model_calls"] == 2 and gate["result"] == "Revised answer."
        assert gate["candidate"]["evidence_fingerprint"] != old["evidence_fingerprint"]
    if change == "late_gap":
        from tests._delivery_candidate_shared import holds as persisted_holds

        assert [row["subreason"] for row in persisted_holds(root) if row["reason"] == "evidence_changed"] == ["unverifiable"]
    if change == "recover":
        assert "unavailable" not in gate["dispositions"] and gate["candidate"]["evidence_current"] is True
        assert gate["candidate"]["subject_sha256"] and "child2" not in gate["usage"].get("terminal_host_notice", "")
    else:
        assert gate["dispositions"]["unavailable"] == ["child2"] and gate["candidate"]["evidence_current"] is False
        assert gate["candidate"]["subject_sha256"] == ""
        for subject in (loop_delivery.delivery_subject_projection, loop_delivery.delivery_subject_hash):
            with pytest.raises(OSError, match="Child result dispositions"):
                subject(tool_ctx, gate["trace"])


@pytest.mark.parametrize("children", [1, 30])
def test_an_ordinary_round_reads_no_child_result_whatever_the_number_of_children(tmp_path, monkeypatch, children):
    """Before each model call of a round that retains no answer, no child result is read, at one child or thirty;
    the delivery that ends the task still reads them through the same spied reader (calls are counted, since the
    evidence read swallows a raised exception)."""
    import ouroboros.loop as loop

    root = tmp_path / "data"
    root.mkdir()
    for index in range(children):
        _child(root, f"child{index}")
        _dispose(root, f"child{index}")
    (root / "fact.txt").write_text("one tool result", encoding="utf-8")
    reads, at_model_call, real = [], [], loop._load_direct_child_results

    def spy(*args, **kwargs):
        reads.append(args[1:])
        return real(*args, **kwargs)

    monkeypatch.setattr(loop, "_load_direct_child_results", spy)
    read_fact = {"content": None, "tool_calls": [{"id": "read-fact", "type": "function", "function": {
        "name": "read_file", "arguments": json.dumps({"path": "fact.txt"})}}]}
    gate = run_gate(root, monkeypatch, [read_fact, "Final answer."], on_call=lambda: at_model_call.append(len(reads)))
    assert gate["result"] == "Final answer." and gate["model_calls"] == 2
    assert at_model_call == [0, 0], "an ordinary round read child results"
    assert reads and set(reads) == {("parent1", "parent1")}, "the delivery reads the children through this reader"


def test_a_content_only_change_keeps_the_childs_identity_and_delivers(tree, monkeypatch):
    import ouroboros.loop as loop
    from ouroboros.tools.join_ledger import _child_result_sha256, _load_direct_child_results

    root, stores = tree
    holds = _holds(monkeypatch)
    before = {row["task_id"]: _child_result_sha256(row) for row in _load_direct_child_results(root, "parent1", "parent1")}
    done = _inject_once(monkeypatch, loop, "_finalize_task_services", lambda: _change(root, stores, "content_only"))
    gate = run_gate(root, monkeypatch, ["First answer."])
    after = {row["task_id"]: _child_result_sha256(row) for row in _load_direct_child_results(root, "parent1", "parent1")}
    assert done and after == before
    assert gate["result"] == "First answer." and gate["model_calls"] == 1 and holds == []
