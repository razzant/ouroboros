"""Review history producers, authored materializer, task selection and new readers.

The plan family reads the records the retired plan-review engine left (recorded from its
real flows, ``tests/fixtures/legacy_plan_dispute``); the commit/change family runs its real
producers with only the review model dispatch a local fixture. Nothing calls a provider.
"""
import json
import threading
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ouroboros import plan_record, platform_layer, store
from ouroboros import review_history_view as view
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.context import _task_authority_projection
from ouroboros.context_budget import OWNER_WORDS_KIND, bound_host_row
from ouroboros.context_compaction import context_reclaim_transcript_sha256, context_units
from ouroboros.loop_messages import CONTEXT_FACTS_NAME
from ouroboros.loop_round_limits import _run_authored_context_view
from ouroboros.loop_tool_execution import process_tool_results
from ouroboros.task_results import load_task_result
from ouroboros.tools.compact_context import RECEIPT_ROW_PREFIX, _compact_context, record_context_view, view_notes
from tests import _legacy_plan_shared as legacy
from tests._main_loop import call, main_loop as main_loop
from tests._plan_tool_calls import plan_with_open_and_withdrawn_objections
from tests._tool_result_delivery_shared import review_menu_entries
from tests.test_plan_dispute_history import (
    _first_two_rounds, _state, harness as _plan_harness, LATE_FEEDBACK, RATIONALE, OWNER_CHOICES, RAW_REASON,
)
from tests.test_review_history_view import commit_view, record_view, same_decisions

harness = _plan_harness

NOTE = "I retain charts. The owner authorized no new service; the rejected tables recommendation remains attributed evidence."


def _capture(ctx):
    canonical = getattr(ctx, "budget_drive_root", "") or ctx.drive_root  # a task with its own data folder names it
    runtime = _task_authority_projection(SimpleNamespace(drive_root=ctx.drive_root, budget_drive_root=canonical,
                                                         repo_dir=ctx.repo_dir), {"id": ctx.task_id})
    prefix, tail = view.capture_review_history_messages(runtime, task_id=ctx.task_id, drive_root=canonical)
    return [{"role": "system", "content": json.dumps(prefix)}, {"role": "user", "content": "Finish the authorized deck."}, *tail]


def _apply(ctx, messages, *, note=NOTE, transfers=(), review_notes=(), expected_view_revision="", fit=None, during=(),
           keep_unit_ids=(), unexposed_row=None, restore_unit_refs=(), arrival=None):
    """Actual tool observation, complete tool batch, materialization and publication (``during``: ``(target, name,
    value)`` patches held only while the round boundary materializes the view)."""
    schemas, observed_fits = [], []
    def measure(candidate, tools):
        observed_fits.append(deepcopy(candidate))
        return fit(candidate, tools) if fit else {"accepted": True, "strict_bound_proven": False}
    tools = SimpleNamespace(_ctx=ctx)
    ctx.messages = messages
    ctx.active_context_mode = "max"
    record_context_view(ctx, messages, schemas)
    if unexposed_row is not None:
        ctx._last_context_observation["exposed_units"] = [
            {"unit_id": u.unit_id, "raw_sha256": u.raw_sha256}
            for u in context_units(messages, scope="dialogue") if messages[u.start] is not unexposed_row]
    args = {"working_note": note, "keep_unit_ids": list(keep_unit_ids), "review_transfers": list(transfers),
            "review_notes": list(review_notes), "expected_view_revision": expected_view_revision,
            "restore_unit_refs": list(restore_unit_refs)}
    response = _compact_context(ctx, **args)
    assert "requested" in response, response
    messages.append(call("compact_context", args, "compact"))
    execution = {"fn_name": "compact_context", "is_error": False, "tool_call_id": "compact",
                 "result": response, "args_for_log": {"working_note": note}, "trace_ref": {}}
    process_tool_results([execution], messages, {"tool_calls": []}, lambda _: None, tools,
                         fit_candidate=measure, tool_schemas=schemas)
    if arrival is not None:
        messages.append(arrival)
    frame = SimpleNamespace(tools=tools, tool_schemas=schemas, fit_candidate=measure, round_idx=4,
        drive_root=ctx.drive_root, drive_logs=ctx.drive_root / "logs", task_id=ctx.task_id,
        event_queue=None, emit_progress=lambda _: None)
    with pytest.MonkeyPatch.context() as patch:
        for target, name, value in during:
            patch.setattr(target, name, value)
        after = _run_authored_context_view(messages, frame, ctx._pending_compaction, None)
    return after, ctx._context_view_receipt, observed_fits


def _three(harness):
    """The retired engine's three closed note rounds, as recorded (``three_rounds``): two_rounds,
    then round 3 with s1 note 'units' ('State chart units'). Returns the context and s1's
    round-1 answer."""
    meta = legacy.plant_recorded(harness.drive, "three_rounds", workspace=harness.workspace)
    return harness.make_ctx(), meta["raw"]


def _index(messages):
    return [json.loads(row["content"].partition("\n")[2])["current"]
            for row in messages if view.REVIEW_CONTEXT_INDEX_KEY in row]


def test_three_waves_actor_note_cold_author_and_later_round_keep_current_index(harness, monkeypatch):
    ctx, raw = _three(harness)
    messages = _capture(ctx)
    history, operative = view.current_plan_history(ctx)
    assert operative["spec"]
    assert raw in [b["value"] for b in view.split_review_history(history)["bodies"]]
    before_state = deepcopy(_state(harness))
    after, receipt, fits = _apply(ctx, messages)
    assert receipt["status"] == "applied", receipt
    saved = load_task_result(ctx.drive_root, ctx.task_id, strict=True)
    pointer = saved[view.SELECTED_VIEW_FIELD]
    selected = view.load_review_history_view(pointer, lambda ref: read_actor_source_bytes(ctx.drive_root, ctx.task_id, ref))
    capsule = selected["capsule"]
    assert capsule in after and NOTE in str(capsule)
    assert selected["covered"]
    assert raw not in [b.get("value") for b in view.selected_review_history(history,
        drive_root=ctx.drive_root, task_id=ctx.task_id, operative_subject=operative)["bodies"]]
    assert RAW_REASON not in str(after), [(i, row.get("role"), list(row), str(row.get("content"))[:120]) for i, row in enumerate(after) if RAW_REASON in str(row)]
    assert OWNER_CHOICES in str(after), "attachment absent after ordinary note"
    assert same_decisions(_index(after)[-1], history)
    assert _index(after)[-1]["operative_subject"]["spec"] == operative["spec"]
    checkpoint = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, receipt["checkpoint_ref"]))
    assert RAW_REASON in str(checkpoint["messages"])
    assert any(view.REVIEW_CONTEXT_INDEX_KEY in row for row in fits[-1])
    assert _state(harness) == before_state  # note is not a plan attempt or a paid cycle
    from tests.test_review_history_context import core, plan_for
    plan = plan_for(core(extra=checkpoint["messages"][2:]), monkeypatch, data_root=ctx.drive_root)
    rebound = plan.reproject_for_route(window_tokens=900_000, known_window=True, ratio=1.0,
        output_reserve=65_536, tool_schemas=[], current_messages=after)
    for mode in ("max", "low", "nano"):
        assert rebound.messages_for(mode)[1:] == after[1:]
        assert RAW_REASON not in str(rebound.messages_for(mode))
    cold = _capture(harness.make_ctx())
    assert capsule in cold and RAW_REASON not in str(cold) and OWNER_CHOICES in str(cold)
    assert same_decisions(_index(cold)[-1], history)
    # A later recorded round lands after the selection (a cold author's closed round 4,
    # s1 note 'late'): its body is not covered by the selection and stays in the view.
    legacy.advance_recorded(ctx.drive_root, "three_rounds_then_late_note", workspace=harness.workspace)
    new_history, new_operative = view.current_plan_history(ctx)
    newer = view.selected_review_history(new_history, drive_root=ctx.drive_root, task_id=ctx.task_id, operative_subject=new_operative)
    assert any("New uncovered requirement" in str(body["value"]) for body in newer["bodies"])


def test_explicit_attachment_transfer_requires_current_spec_and_keeps_ordinary_note_full(harness):
    ctx, _ = _three(harness)
    after, receipt, _ = _apply(ctx, _capture(ctx))
    assert receipt["status"] == "applied" and OWNER_CHOICES in str(after)
    options = view.attachment_transfer_options(ctx)
    assert options["sources"] and options["decision_ids"]
    transfer = {"source": options["sources"][0], "operative_spec_sha256": options["operative_spec_sha256"],
                "decision_ids": options["decision_ids"]}
    # Same model's new declaration uses the already authored current spec; no
    # fabricated new plan identity or semantic-coverage checker is involved.
    shorter, receipt, _ = _apply(ctx, after, note=NOTE, transfers=[transfer])
    assert receipt["status"] == "applied", receipt
    assert OWNER_CHOICES not in str(_index(shorter)[-1])
    assert "author_transferred_to_operative_spec" in str(_index(shorter)[-1])
    assert OWNER_CHOICES not in str(_capture(harness.make_ctx()))
    history, operative = view.current_plan_history(ctx)
    changed = deepcopy(operative)
    changed["spec"]["decisions"][0]["why"] = "Changed owner choice"
    restored = view.selected_review_history(history, drive_root=ctx.drive_root, task_id=ctx.task_id, operative_subject=changed)
    assert OWNER_CHOICES in str(restored["mandatory"])
    stale = {**transfer, "operative_spec_sha256": "0" * 64}
    with pytest.raises(ValueError):
        view.validate_attachment_transfers(history, operative, [stale])


@pytest.mark.parametrize("failure", ["fit", "save"])
def test_rejected_fit_or_task_selection_save_restores_raw_without_false_durability(harness, monkeypatch, failure):
    ctx, _ = _three(harness)
    messages = _capture(ctx)
    if failure == "save":
        def fail(*a, **kw):
            raise OSError("synthetic task selection write failure")
        monkeypatch.setattr(view, "publish_review_history_view", fail)
    fit = (lambda rows, tools: {"accepted": not any("[Context view receipt]" in str(row) for row in rows)}) if failure == "fit" else None
    after, receipt, _ = _apply(ctx, messages, fit=fit)
    assert receipt["status"] == ("fit_rejected" if failure == "fit" else "selection_failed")
    assert RAW_REASON in str(after)
    assert view.SELECTED_VIEW_FIELD not in load_task_result(ctx.drive_root, ctx.task_id, strict=True)
    if failure == "save":  # the next request says so in fixed words; the error stays on the receipt, no candidate claim
        _assert_refusal_notice(_receipts(after)[-1], retryable=False)
        assert receipt["review_selection_error"] == "OSError: synthetic task selection write failure", receipt
        assert after[:-1] == messages and set(receipt) == ATTEMPT_FACTS, receipt


def test_lost_selected_source_restores_full_and_names_gap_without_buying_review(harness):
    ctx, _ = _three(harness)
    sub = harness.install({})
    _, receipt, _ = _apply(ctx, _capture(ctx))
    from tests._source_store_helpers import delete_retained_source

    ref = receipt["selected_review_history_view"]["source_ref"]
    delete_retained_source(ctx.drive_root, ctx.task_id, ref)
    cold = _capture(harness.make_ctx())
    assert RAW_REASON in str(cold) and "REVIEW_HISTORY_VIEW_SOURCE_UNAVAILABLE" in str(cold)
    assert _index(cold)[-1]["status"] == "source_unavailable"
    assert sub.calls == []


def test_fresh_producer_index_is_counted_before_batch_allocation_and_delivered_after_pair(harness):
    ctx, _ = _first_two_rounds(harness)
    messages = _capture(ctx)
    ctx._pending_review_context = {}
    # The next recorded round lands (s1 note 'units': "State chart units") and its producer
    # notifies the plan family, as every plan_task round did.
    result = legacy.advance_recorded(ctx.drive_root, "three_rounds", workspace=harness.workspace)["round3_result"]
    view.queue_review_history_context(ctx, family="plan")
    assert ctx._pending_review_context == {"plan": ""}
    observed = []
    def measure(rows, schemas):
        observed.append(deepcopy(rows))
        return {"accepted": True, "estimated_input_tokens": 10, "response_reserve_tokens": 1,
                "capacity_total_tokens": 100_000, "strict_bound_proven": False}
    messages.append(call("plan_task", {}, "plan-result"))
    result_row = {"fn_name": "plan_task", "is_error": False, "tool_call_id": "plan-result",
                  "result": str(result), "args_for_log": {}, "trace_ref": {}}
    process_tool_results([result_row], messages, {"tool_calls": []}, lambda _: None, SimpleNamespace(_ctx=ctx),
                         fit_candidate=measure, tool_schemas=[])
    assert observed and all("State chart units" in str(rows) for rows in observed)
    last_pair = next(i for i, row in enumerate(messages) if row.get("tool_call_id") == "plan-result")
    assert messages[last_pair - 1]["tool_calls"][0]["id"] == "plan-result"
    assert all(row.get("role") != "tool" for row in messages[last_pair + 1:])
    assert "State chart units" in str(messages[last_pair + 1:])
    assert ctx._pending_review_context == {}
    # Park/resume serializes these canonical rows, not an ephemeral side queue.
    restored = json.loads(json.dumps(messages))
    assert "State chart units" in str(_index(restored)[-1])


from tests.test_review_cold_history import staged_body as _staged_body, _run, _dispatch  # noqa: E402

staged_body = _staged_body


@pytest.mark.parametrize(("surface", "own_folder"), [("commit", False), ("change", False), ("commit", True), ("change", True)])
def test_commit_and_change_use_same_authored_selection_and_cold_packet(staged_body, tmp_path, monkeypatch, surface, own_folder):
    """``own_folder``: a project-room task works from its own data folder; its selection is published to the
    install's canonical folder and the next wave's brief reads it there."""
    from pathlib import Path
    from ouroboros import capability_evidence, reviewer_window, review_substrate, review_ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.tools.registry import ToolContext
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _brief_text

    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda *a, **k: 1_000_000)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "6")
    root, drive = Path(staged_body["repo"]), tmp_path / "authored-review"
    own = drive / "state" / "headless_tasks" / "shared-review-view" / "data" if own_folder else drive

    def context():
        return ToolContext(repo_dir=root, drive_root=own, task_id="shared-review-view",
                           budget_drive_root=str(drive) if own_folder else "",
                           task_metadata={"budget_drive_root": str(drive)} if own_folder else {})

    records = []
    for version in range(3):
        ctx = context()
        (root / "ouroboros/tools/review.py").write_text(f"RULES = 'authored version {version}'\n", encoding="utf-8")
        shared.git(root, "add", "-A")
        monkeypatch.setattr(review_substrate, "run_review_request", _dispatch([], f"Argument for version {version}"))
        records.append(_run(ctx, surface, "Keep the original reviewed rationale."))
    review_ledger.note_author_decision(drive, records[0], {"disposition": "rejected", "rationale": RATIONALE})
    history = review_dispute_history(drive_root=drive, repo_root=root, task_id=ctx.task_id, attempts_root=own)
    assert len(history["rounds"]) == 3
    after, receipt, _ = _apply(ctx, _capture(ctx))
    assert receipt["status"] == "applied", receipt
    assert view.SELECTED_VIEW_FIELD in load_task_result(drive, ctx.task_id, strict=True)
    assert same_decisions(commit_view(after), history)  # one contribution per record, verbatim
    cold = _capture(context())
    assert NOTE in str(cold) and RATIONALE in str(cold)
    assert not [row for row in cold if view.REVIEW_HISTORY_MESSAGE_KEY in row]
    briefs = []
    monkeypatch.setattr(review_substrate, "run_review_request", _dispatch(briefs, "New fourth version"))
    (root / "ouroboros/tools/review.py").write_text("RULES = 'fourth authored version'\n", encoding="utf-8")
    shared.git(root, "add", "-A")
    _run(context(), surface, "New argument remains full.")
    assert briefs
    for brief in briefs:
        text = _brief_text(brief)
        assert NOTE in text and RATIONALE in text
        assert "actor_authored_view" in text


GATE_FINDING = "The new helper drops the error path the caller relies on. GATE_FAIL_FINDING_END"


def _failing_dispatch():
    from tests import _contributor_packet_shared as shared_packet

    golden = shared_packet.golden_substrate([])

    def run(request, **kwargs):
        result = golden(request, **kwargs)
        for actor in result.actors:
            value = json.loads(actor["raw_text"])
            change = value if isinstance(value, list) else value["change"]
            (change or value["coupling"])[0].update(verdict="FAIL", severity="critical", reason=GATE_FINDING)
            actor["raw_text"] = json.dumps(value, ensure_ascii=False)
        return result

    return run


@pytest.mark.parametrize("dispatch", ["fail", "crash"])
def test_first_commit_gate_wave_reaches_the_next_request_after_the_authors_fold(
        staged_body, tmp_path, monkeypatch, dispatch):
    """#1723: the commit panel queues the same review view review_change does.

    The first wave of the task, with no resident index yet: its raw return is
    the only other carrier, and the author's fold removes it. The caller's own
    outcome is unchanged; a crashed wave queues the view and invents no verdict.
    """
    from pathlib import Path

    from ouroboros import capability_evidence, review_ledger, review_substrate, reviewer_window
    from ouroboros.tools.git_review_cycle import _run_non_committing_review_cycle
    from ouroboros.tools.registry import ToolContext

    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda *a, **k: 1_000_000)
    root, drive = Path(staged_body["repo"]), tmp_path / "gate-view"
    ctx = ToolContext(repo_dir=root, drive_root=drive, task_id="gate-view")

    def crash(*_args, **_kwargs):
        raise RuntimeError("reviewer transport crashed")

    monkeypatch.setattr(review_substrate, "run_review_request", _failing_dispatch() if dispatch == "fail" else crash)
    outcome = _run_non_committing_review_cycle(ctx, "fix: drop the redundant helper branch",
                                               skip_advisory_review=True, goal="Ship the bounded file design")
    assert outcome["status"] == "reviewed", outcome  # the outcome returns to its author for the decision
    record = review_ledger.load_record(drive, outcome["review_reference"]["review_record_id"])
    assert record["verdict"]["aggregate"] == ("FAIL" if dispatch == "fail" else "NOT_PERFORMED"), record["verdict"]
    messages = [{"role": "system", "content": "Runtime."}, {"role": "user", "content": "Ship the bounded file design."}]
    assert not _index(messages)  # no resident index precedes this first wave
    messages.append(call("commit_reviewed", {"commit_message": "fix: drop the redundant helper branch"}, "gate"))
    raw_return = json.dumps({"raw_gate_return": "RAW_GATE_RETURN_END", **outcome}, default=str)
    process_tool_results([{"fn_name": "commit_reviewed", "is_error": False, "tool_call_id": "gate",
                           "result": raw_return, "args_for_log": {}, "trace_ref": {}}],
                         messages, {"tool_calls": []}, lambda _: None, SimpleNamespace(_ctx=ctx),
                         fit_candidate=lambda rows, schemas: {"accepted": True, "strict_bound_proven": False},
                         tool_schemas=[])
    after, receipt, fits = _apply(ctx, messages)
    assert receipt["status"] == "applied", receipt
    assert "RAW_GATE_RETURN_END" not in str(after)  # the raw return was folded away
    if dispatch == "fail":
        assert GATE_FINDING in str(after) and GATE_FINDING in str(fits[-1])  # the next model send
        cold = _capture(ToolContext(repo_dir=root, drive_root=drive, task_id=ctx.task_id))
        assert GATE_FINDING in str(cold)
    # The producer's typed notification was consumed once at the tool boundary.
    assert getattr(ctx, "_pending_review_context", None) == {}
    for index in (record_view(messages, record["record_id"]), record_view(after, record["record_id"])):
        # The record itself is behind its one address; the entry names the recorded verdict, never an invented one.
        (entry,) = [e for e in index["addresses"].values() if e["read"].get("tool") == "query_data"]
        assert entry["read"]["arguments"] == {"op": "json", "kind": "review_ledger", "ids": [record["record_id"]]}
        assert f"aggregate verdict {record['verdict']['aggregate']}" in entry["what"] and "rounds" not in index


def test_late_supplement_after_selection_keeps_new_text_and_old_verdict(tmp_path):
    from ouroboros.task_results import load_plan_review_state
    from ouroboros.tools.registry import ToolContext

    task = "history-task"
    # A closed wave whose two slots were still in flight, as recorded.
    original = legacy.plant_recorded(tmp_path, "closed_wave_late_pending")["original"]
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path, task_id=task)
    after, receipt, _ = _apply(ctx, _capture(ctx))
    assert receipt["status"] == "applied"
    assert view.SELECTED_VIEW_FIELD in load_task_result(tmp_path, task, strict=True)
    # Then the recorded late answer of slot s0, attached as a historical supplement.
    late = legacy.advance_recorded(tmp_path, "closed_wave_late_supplement")
    history, operative = view.current_plan_history(ctx)
    projected = view.selected_review_history(history, drive_root=tmp_path, task_id=task, operative_subject=operative)
    assert any(body["value"] == LATE_FEEDBACK for body in projected["bodies"])
    assert projected["mandatory"]["rounds"][-1]["aggregate"] == original["aggregate"]
    cold = _capture(ctx)
    assert any(LATE_FEEDBACK in row["content"] or json.dumps(LATE_FEEDBACK)[1:-1] in row["content"] for row in cold if view.REVIEW_HISTORY_MESSAGE_KEY in row)
    assert load_plan_review_state(tmp_path, task)["waves"][-1]["historical_supplements"][0]["operation_id"] == late["operation_id"]


RAW_CRITIC = "Complete critic reasoning, still attributed. " * 180 + "RAW_CRITIC_END"
SPEC = {"goal": "Keep the authored plan", "decisions": [{"choice": "A", "rejected": ["B"], "why": "Owner's reason"}]}


def _seed_main(f):
    """One closed earlier-schema wave as the task's only plan record."""
    f.ctx.task_id = "authored-main"
    wave = legacy.with_artifact(f.ctx.drive_root, f.ctx.task_id, legacy.wave(
        1, fingerprint="a" * 64, spec=SPEC, aggregate="GREEN", closed=True, paid=False,
        reviewer_outputs=[{"slot_id": "s1", "text": RAW_CRITIC}]))
    legacy.seed_plan_review_state(f.ctx.drive_root, f.ctx.task_id, legacy.v2_state(wave))
    f.messages.extend(_capture(f.ctx)[2:])


def test_main_physical_observation_selects_typed_review_body_and_keeps_resident_index(main_loop):
    f = main_loop
    _seed_main(f)
    f.run([call("compact_context", {"working_note": NOTE, "keep_unit_ids": []}, "compact"), {"content": "done"}])
    assert f.ctx._context_view_receipt["status"] == "applied"
    assert view.SELECTED_VIEW_FIELD in load_task_result(f.ctx.drive_root, f.ctx.task_id, strict=True)
    assert RAW_CRITIC not in str(f.inputs[-1]["messages"])
    assert NOTE in str(f.inputs[-1]["messages"])
    assert _index(f.ctx.messages)[-1]["operative_subject"]["spec"] == SPEC


NOTE2 = "Second fold: I keep the owner's reason and the spec; the critic's long text is at its source."
ATTEMPT_FACTS = {"status", "review_selection_error", "before_transcript_sha256", "observed_view_revision",
                 "checkpoint_ref", "source_refs"}
O1_REMARK, O1_NEWER, O2_REMARK = "Export is still open.", "Export still open; revision 3 adds it.", "The withdrawn title objection."


@pytest.fixture
def tier(request, monkeypatch):
    """Select the temporary store's lock tier before its header is created."""
    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _path, **_known: request.param == "enforced")
    return request.param


@contextmanager
def _held(lock):
    held, release, failed = threading.Event(), threading.Event(), []

    def hold():
        try:
            with lock():
                held.set()
                release.wait()  # the test always releases in finally; no clock may end contention early
        except Exception as exc:  # noqa: BLE001 -- reported to the waiting test
            failed.append(exc)
            held.set()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(15) and not failed, failed
        yield
    finally:
        release.set()
        holder.join(15)
        assert not holder.is_alive() and not failed, failed


def _store_lock(root, tier):
    return (lambda: store.name_lock(root, store.LOCK_NAME, timeout_sec=5)) if tier == "name" else (
        lambda: store.open_store(root, write=True))


def _container_lock(root, task_id):
    from ouroboros import task_source_store as tss

    box = tss._lock_box(tss._resolve_db_path(root, task_id, None))  # the registry keeps its boxes only weakly
    return lambda: box.lock


def _refused(real, lock, *, once=False):
    """The real operation acquires under a competing lock and zero wait budget."""
    tried = False

    def wrapper(*args, **kwargs):
        nonlocal tried
        if once and tried:
            return real(*args, **kwargs)
        tried = True
        with _held(lock), store.acquisition_budget(0):
            return real(*args, **kwargs)
    return wrapper


def _receipts(messages):
    return [json.loads(row["content"].partition("\n")[2]) for row in messages
            if isinstance(row.get("content"), str) and row["content"].startswith(RECEIPT_ROW_PREFIX)]


def _assert_refusal_notice(notice, *, retryable=True):
    assert set(notice) == {"status", "reason"} and notice["status"] == "selection_failed", notice
    reason = notice["reason"]
    assert "not applied" in reason and "view" in reason and "review selection" in reason, notice
    assert ("busy" in reason and "Inspect the current view" in reason and "fresh fold" in reason
            and "no new review" in reason) is retryable
    assert "StoreBusy:" not in reason and "OSError:" not in reason, notice


def _view_event(ctx):
    rows = (ctx.drive_root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, rows) if row.get("checkpoint_kind") == "context_view"][-1]


def _root(ctx):
    return getattr(ctx, "budget_drive_root", None) or ctx.drive_root


def _durable(ctx):
    return (load_task_result(_root(ctx), ctx.task_id, strict=True) or {}).get(view.SELECTED_VIEW_FIELD)


def _remarks(ctx, pointer):
    selected = view.load_review_history_view(pointer, lambda ref: read_actor_source_bytes(_root(ctx), ctx.task_id, ref))
    return sorted(note.get("remark") for note in selected.get("review_notes") or [])


@pytest.mark.parametrize(("stage", "tier"), [("publication", "enforced"), ("publication", "name"),
                                             ("saved selection read", "name")], indirect=["tier"])
def test_a_refused_fold_keeps_the_view_tells_the_next_request_and_the_next_fold_publishes(stage, tier, main_loop, monkeypatch):
    from ouroboros import review_substrate

    f = main_loop
    _seed_main(f)
    name = "publish_review_history_view" if stage == "publication" else "prepare_review_view"
    monkeypatch.setattr(view, name, _refused(getattr(view, name), _store_lock(_root(f.ctx), tier), once=True))
    monkeypatch.setattr(review_substrate, "run_review_request", lambda *a, **kw: pytest.fail("a fold buys no review"))

    def retry(_kwargs):
        assert _durable(f.ctx) is None
        return call("compact_context", {"working_note": NOTE2, "keep_unit_ids": []}, "compact-2")

    f.run([call("compact_context", {"working_note": NOTE, "keep_unit_ids": []}, "compact-1"),
           retry, {"content": "done"}])
    assert len(f.inputs) == 3
    refused, applied = (payload["messages"] for payload in f.inputs[1:])
    (notice,) = _receipts(refused)
    _assert_refusal_notice(notice)
    assert _index(refused) == _index(f.inputs[0]["messages"])
    assert RAW_CRITIC in str(refused)  # the earlier history is still what the model reads
    assert _durable(f.ctx) and RAW_CRITIC not in str(applied) and NOTE2 in str(applied)
    cold = str(_capture(f.ctx))
    assert RAW_CRITIC not in cold and NOTE2 in cold


def _first_fold(harness):
    """The organ's plan (o1 open, o2 withdrawn); the actor's note on o1 and its group on o2, published."""
    ctx = plan_with_open_and_withdrawn_objections(harness)
    sub = harness.install({})
    observed = _capture(ctx)
    record_context_view(ctx, observed, [])
    entries = review_menu_entries(ctx, json.loads(_compact_context(ctx, inspect=True))["review_decisions"])
    objections = {e["objection_id"]: e for e in entries if e["decision_kind"] == "plan_objection"}
    after, receipt, _ = _apply(ctx, observed, review_notes=[
        {"bound_decision": objections["o1"]["bound_decision"], "remark": O1_REMARK, "reason": "s1 holds it."},
        {"bound_decisions": [objections["o2"]["bound_decision"]], "remark": O2_REMARK, "reason": "s1 withdrew it."}])
    assert receipt["status"] == "applied" and _remarks(ctx, _durable(ctx)) == sorted([O1_REMARK, O2_REMARK]), receipt
    newer = [{"bound_decision": objections["o1"]["bound_decision"], "remark": O1_NEWER, "reason": "Revision 3 is drafted."}]
    return ctx, sub, after, newer


@pytest.mark.parametrize("kind", ["retained", "container", "hard", "bad identity"])
@pytest.mark.parametrize("tier", ["name"], indirect=True)
def test_restore_refusal_precedes_the_review_selection(harness, kind, tier):
    from ouroboros import evidence_packs as packs, source_retention, task_source_store as tss
    from ouroboros.artifacts import store_actor_source_bytes

    ctx, sub, first, newer = _first_fold(harness)
    earlier, root, task = _durable(ctx), _root(ctx), ctx.task_id
    texts = [{"role": "user", "content": "Earlier request."},
             {"role": "assistant", "content": "Exact earlier source known only from the checkpoint."}]
    unit, = context_units(texts, scope="dialogue")
    placement = root / "state" / "headless_tasks" / task / "data" if kind == "retained" else root
    checkpoint = store_actor_source_bytes(placement, task, category="context_checkpoints", source_id="restore-fixture",
                                          data=json.dumps({"messages": texts}).encode(), extension="json")
    ref = {"checkpoint_ref": checkpoint, "unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}
    arrival = bound_host_row(OWNER_WORDS_KIND, "Arrival after the view observation.")
    patches = [(view, "prepare_review_view", lambda *a, **kw: pytest.fail("the source read has not succeeded"))]

    if kind == "retained":
        locations = source_retention._source_locations

        def busy_locations(*args, **kwargs):
            with _held(_store_lock(root, tier)), store.acquisition_budget(0):
                yield from locations(*args, **kwargs)

        patches.append((source_retention, "_source_locations", busy_locations))
    elif kind in {"container", "hard"}:
        open_container = tss._ro_conn

        def busy_container(root, task, container_path=None, rel_path=None, **kwargs):
            if rel_path == checkpoint["path"]:
                raise tss.ContainerLockBusy("synthetic restore checkout lock")
            return open_container(root, task, container_path, rel_path, **kwargs)

        patches.append((tss, "_ro_conn", busy_container))
    if kind == "hard":
        # The exact pack fallback may fail with a hard cause even after a busy container.
        hard = store.StoreBusy("synthetic restore fallback cannot inspect its store", reason="uninspectable")

        def refuse_pack(*args, **kwargs):
            assert kwargs["rel_path"] == checkpoint["path"] and store.bounded_wait(10) == 0
            raise hard

        patches.append((packs, "_locate", refuse_pack))
        with pytest.raises(store.StoreBusy) as raised:
            _apply(ctx, first, note=NOTE2, restore_unit_refs=[ref], review_notes=newer, during=patches)
        assert raised.value is hard and _durable(ctx) == earlier
        return
    if kind == "bad identity":
        ref["raw_sha256"] = "0" * 64

    result, receipt, fits = _apply(ctx, first, note=NOTE2, restore_unit_refs=[ref], review_notes=newer,
                                   during=patches, arrival=arrival)
    assert _durable(ctx) == earlier and result[:-1] == first and result[-2] == arrival
    assert NOTE2 not in [note["first_line"] for note in view_notes(result)] and texts[1]["content"] not in str(result)
    if kind == "bad identity":
        assert receipt["status"] == "source_unavailable" and not receipt.get("retry_later")
        assert _receipts(result)[-1]["status"] == "source_unavailable"
        return

    _assert_refusal_notice(_receipts(result)[-1])
    assert receipt["status"] == "selection_failed" and receipt["retry_later"]
    assert set(receipt) == ATTEMPT_FACTS - {"checkpoint_ref"} | {"retry_later"}
    assert receipt["source_refs"] == (ref,) and receipt["before_transcript_sha256"] == context_reclaim_transcript_sha256(first)
    assert _view_event(ctx)["source_refs"] == [ref] and fits[-1] == result
    restored, receipt, _ = _apply(ctx, result, note=NOTE2, restore_unit_refs=[ref], review_notes=newer)
    assert receipt["status"] == "applied" and arrival in restored
    assert NOTE2 in [note["first_line"] for note in view_notes(restored)]
    assert any(row["role"] == "user" and texts[1]["content"] in str(row["content"]) for row in restored)
    assert texts[1] not in restored and _remarks(ctx, _durable(ctx)) == sorted([O1_NEWER, O2_REMARK])
    assert not sub.calls


@pytest.mark.parametrize(("reader", "tier"), [("plan record", "name"), ("source container", "enforced")], indirect=["tier"])
def test_a_refusal_a_reader_turns_into_absence_never_drops_earlier_accounts(reader, tier, harness):
    """The plan record reader turns a refused read into a gap and the previous selection's reader a busy container into
    no selection; the earlier group then failed revalidation and was published away. Now the fold fails instead."""
    ctx, sub, first, newer = _first_fold(harness)
    earlier = _durable(ctx)
    if reader == "plan record":
        patch = (plan_record, "read_document", _refused(plan_record.read_document, _store_lock(_root(ctx), tier), once=True))
    else:
        # Make only the earlier selection unreadable, not writes of the new candidate to the same container.
        load = view.load_review_history_view
        blocked = _refused(load, _container_lock(_root(ctx), ctx.task_id))
        patch = (view, "load_review_history_view",
                 lambda pointer, read: (blocked if pointer == earlier else load)(pointer, read))
    after, receipt, _ = _apply(ctx, first, note=NOTE2, review_notes=newer, during=[patch])
    assert receipt["status"] == "selection_failed" and receipt["retry_later"], receipt
    assert receipt["review_selection_error"].startswith(("StoreBusy: ", "EvidenceUnavailable: ")), receipt
    assert set(receipt) == ATTEMPT_FACTS | {"retry_later"}, receipt
    assert _durable(ctx) == earlier and after[:-1] == first
    _assert_refusal_notice(_receipts(after)[-1])
    assert O2_REMARK in str(_capture(harness.make_ctx()))  # cold, the earlier accounts stand
    again, receipt, _ = _apply(ctx, after, note=NOTE2, review_notes=newer)  # the lock gone: the same request applies
    assert receipt["status"] == "applied" and _remarks(ctx, _durable(ctx)) == sorted([O1_NEWER, O2_REMARK]), receipt
    assert sub.calls == []


@pytest.mark.parametrize("failure", ["busy", "permission"])
def test_initial_checkpoint_refusal_at_the_round_boundary(harness, failure):
    from ouroboros import artifacts

    ctx, sub, first, newer = _first_fold(harness)
    earlier = _durable(ctx)
    arrival = bound_host_row(OWNER_WORDS_KIND, "Arrival after the view observation.")
    save, writes = artifacts.store_actor_source_bytes, []
    blocked = _refused(save, _container_lock(ctx.drive_root, ctx.task_id))

    def initial_checkpoint(root, task, **kwargs):
        assert kwargs["category"] == "context_checkpoints"
        is_receipt = "receipt" in json.loads(kwargs["data"])
        writes.append(is_receipt)
        if is_receipt:
            return save(root, task, **kwargs)
        if failure == "permission":
            raise PermissionError("read-only folder named locked")
        return blocked(root, task, **kwargs)

    result, receipt, fits = _apply(ctx, first, note=NOTE2, review_notes=newer, arrival=arrival, during=[
        (artifacts, "store_actor_source_bytes", initial_checkpoint),
        (view, "prepare_review_view", lambda *a, **kw: pytest.fail("the required checkpoint was not saved"))])
    assert _durable(ctx) == earlier and result[:-1] == first and result[-2] == arrival
    assert NOTE2 not in [note["first_line"] for note in view_notes(result)]
    assert fits[-1] == result
    notice = _receipts(result)[-1]
    if failure == "permission":
        assert writes.count(False) == 1  # The initial checkpoint is not retried.
        assert receipt["status"] == notice["status"] == "checkpoint_failed" and not receipt.get("retry_later")
        # Saving locally and promoting the exact receipt can both call the storage writer.
        saved = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, notice["receipt_source"], retained=False))
        assert saved["stage"] == "candidate_materialization" and saved["published"] is False
        assert saved["receipt"]["status"] == "checkpoint_failed"
        return

    assert writes == [False]  # The refusal must not attempt another write to the same container.
    _assert_refusal_notice(notice)
    assert receipt["retry_later"] and set(receipt) == ATTEMPT_FACTS - {"checkpoint_ref", "source_refs"} | {"retry_later"}
    assert receipt["before_transcript_sha256"] == context_reclaim_transcript_sha256(first)
    assert "receipt_source" not in _view_event(ctx)
    again, receipt, _ = _apply(ctx, result, note=NOTE2, review_notes=newer)
    assert receipt["status"] == "applied" and arrival in again
    assert _remarks(ctx, _durable(ctx)) == sorted([O1_NEWER, O2_REMARK]) and not sub.calls


def _refusal(reason, rollback, written):
    publish = view.publish_review_history_view

    def refuse(*args, **kwargs):  # an outcome no held lock produces on demand
        if written:
            publish(*args, **kwargs)
        error = store.StoreBusy("synthetic store refusal", reason=reason)
        if rollback != "absent":
            error.rollback_confirmed = rollback
        raise error
    return refuse


@pytest.mark.parametrize(("name", "reason", "rollback", "written"), [
    ("publish_review_history_view", "contention", False, True), ("publish_review_history_view", "contention", "absent", False),
    ("publish_review_history_view", "contention", False, False), ("publish_review_history_view", "uninspectable", True, False),
    ("prepare_review_view", "uninspectable", True, False)])
def test_a_refusal_that_may_have_written_or_is_not_contention_still_propagates(harness, name, reason, rollback, written):
    ctx, _ = _three(harness)
    with pytest.raises(store.StoreBusy):
        _apply(ctx, _capture(ctx), during=[(view, name, _refusal(reason, rollback, written))])
    assert bool(_durable(ctx)) is written


@pytest.mark.parametrize("tier", ["enforced"], indirect=True)
@pytest.mark.parametrize("refused_fit", [{"accepted": False}, {"accepted": True, "capacity_deficit_tokens": 1}])
def test_a_refused_publication_claims_nothing_of_its_candidate_and_a_row_that_does_not_fit_stays_out(tier, harness, refused_fit):
    """Even a fitted candidate that actually proposes retiring a host row leaves only attempt facts on refusal."""
    ctx, _ = _three(harness)
    old, new = (bound_host_row(CONTEXT_FACTS_NAME, text) for text in ("Earlier measurements", "Current measurements"))
    messages = [*_capture(ctx), old, new]
    observed = deepcopy(messages)
    keep = [u.unit_id for u in context_units(messages, scope="dialogue") if messages[u.start] is new]
    assert len(keep) == 1

    def fit(rows, _tools):  # the applied candidate fits; the full earlier view with any receipt row does not
        return refused_fit if RAW_REASON in str(rows) and _receipts(rows) else {"accepted": True}

    after, receipt, fits = _apply(ctx, messages, fit=fit, keep_unit_ids=keep, unexposed_row=old,
        during=[(view, "publish_review_history_view", _refused(view.publish_review_history_view, _store_lock(_root(ctx), tier)))])
    assert after is messages and after[:len(observed)] == observed and not _receipts(after)
    assert fits[-1][:-1] == after  # the only thing considered for the actual next request was an appended refusal
    _assert_refusal_notice(_receipts(fits[-1])[-1])
    assert RAW_REASON in str(after) and _durable(ctx) is None
    assert receipt["status"] == "selection_failed" and receipt["retry_later"]
    assert set(receipt) == ATTEMPT_FACTS | {"retry_later"}, receipt
    assert receipt["before_transcript_sha256"] == context_reclaim_transcript_sha256(after)
    assert receipt["observed_view_revision"] == context_reclaim_transcript_sha256(observed)
    checkpoint = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, receipt["checkpoint_ref"]))
    assert checkpoint["messages"] == observed

    event = _view_event(ctx)
    assert event["receipt_stage"] == "candidate_materialization"
    saved = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, event["receipt_source"]))
    assert saved["stage"] == event["receipt_stage"] and saved["published"] is False
    proposal = saved["receipt"]
    assert proposal["status"] == "applied" and proposal["retired_host_row_ids"]
    assert old not in fits[-2] and new in fits[-2]  # actual candidate, not a fabricated receipt field
    assert proposal["retired_host_rows_source"] == json.loads(json.dumps(receipt["checkpoint_ref"]))

    event_facts = {key: value for key, value in event.items()
                   if key not in {"ts", "type", "task_id", "round", "checkpoint_kind", "receipt_stage",
                                  "receipt_source", "at_source"}}
    assert event["at_source"].keys() <= {"checkpoint_ref", "source_refs"}
    event_facts.update({key: proposal[key] for key in event["at_source"]})
    assert event_facts == json.loads(json.dumps(receipt)), event


def test_a_noncontention_refusal_masked_by_the_plan_reader_still_propagates(harness):
    ctx, _, first, newer = _first_fold(harness)
    earlier = _durable(ctx)
    with pytest.raises(store.StoreBusy) as exc:
        _apply(ctx, first, note=NOTE2, review_notes=newer, during=[
            (plan_record, "read_document", _refusal("uninspectable", True, False))])
    assert exc.value.reason == "uninspectable" and _durable(ctx) == earlier


def test_a_verified_pack_copy_of_the_previous_selection_is_not_a_read_gap(harness):
    from ouroboros import task_source_store as tss
    from tests import _legacy_packs

    ctx, sub, first, newer = _first_fold(harness)
    ref = _durable(ctx)["source_ref"]
    raw = read_actor_source_bytes(_root(ctx), ctx.task_id, ref)
    assert _legacy_packs.pack_task(_root(ctx), ctx.task_id) is not None
    tss.put_source(_root(ctx), ctx.task_id, ref["path"], raw, category=tss.CHECKPOINT_CATEGORY, source_id="review-history-view")
    real, blocked = tss._ro_conn, []

    def refuse_old(root, task, container_path=None, rel_path=None, **kwargs):
        if rel_path == ref["path"]:
            blocked.append(rel_path)
            raise tss.ContainerLockBusy("held selection row")
        return real(root, task, container_path, rel_path, **kwargs)

    result, receipt, _ = _apply(ctx, first, note=NOTE2, review_notes=newer, during=[(tss, "_ro_conn", refuse_old)])
    assert blocked and receipt["status"] == "applied" and NOTE2 in str(result)
    assert _remarks(ctx, _durable(ctx)) == sorted([O1_NEWER, O2_REMARK]) and not sub.calls


def test_hard_recorded_read_refusal_precedes_direct_contention():
    from ouroboros.review_history import complete_reads, note_read_gap

    hard = store.StoreBusy("inspection unavailable", reason="uninspectable")
    with pytest.raises(store.StoreBusy) as raised, complete_reads():
        note_read_gap(hard)
        raise store.StoreBusy("subsequent read contention", reason="contention")
    assert raised.value is hard


def test_busy_inherited_selection_is_not_read_again_and_no_replacement_is_retained(harness):
    from ouroboros import task_source_store as tss

    ctx, _, first, newer = _first_fold(harness)
    earlier = _durable(ctx)
    path, attempted, retained = earlier["source_ref"]["path"], [], []
    real, retain = tss._ro_conn, view.retain_review_history_view

    def refuse_old(root, task, container_path=None, rel_path=None, **kwargs):
        if rel_path == path:
            attempted.append(rel_path)
            raise tss.ContainerLockBusy("held selection row")
        return real(root, task, container_path, rel_path, **kwargs)

    def retain_candidate(*args, **kwargs):
        retained.append(True)
        return retain(*args, **kwargs)

    result, receipt, _ = _apply(ctx, first, note=NOTE2, review_notes=newer, during=[
        (tss, "_ro_conn", refuse_old), (view, "retain_review_history_view", retain_candidate)])
    assert receipt["status"] == "selection_failed" and receipt["retry_later"], receipt
    assert _durable(ctx) == earlier and result[:-1] == first
    assert attempted == [path] and not retained


@pytest.mark.parametrize("failure", ["lookup", "member", "none"])
def test_busy_selection_container_retains_its_cause_through_alternate_pack(harness, failure):
    from contextlib import nullcontext

    from ouroboros import evidence_packs as packs, task_source_store as tss
    from tests import _legacy_packs

    ctx, _, first, newer = _first_fold(harness)
    earlier = _durable(ctx)
    ref = earlier["source_ref"]
    raw = read_actor_source_bytes(_root(ctx), ctx.task_id, ref)
    assert _legacy_packs.pack_task(_root(ctx), ctx.task_id) is not None
    tss.put_source(_root(ctx), ctx.task_id, ref["path"], raw, category=tss.CHECKPOINT_CATEGORY, source_id="review-history-view")
    real, member, waits = tss._ro_conn, packs.member_bytes, []

    def refuse_old(root, task, container_path=None, rel_path=None, **kwargs):
        if rel_path == ref["path"]:
            if failure == "none":
                return nullcontext((None, None, rel_path))
            raise tss.ContainerLockBusy("held selection row")
        return real(root, task, container_path, rel_path, **kwargs)

    def own(root, task, **kwargs):
        assert kwargs.get("rel_path") == ref["path"]
        return [], [packs.SidecarCorrupt("unreadable synthetic legacy sidecar")]

    def inspect_index(root, query, params, **kwargs):
        waits.append(store.bounded_wait(10))
        return []  # the old sidecar is unreadable and the index holds no copy

    def broken_member(*args, **kwargs):
        if args[1].get("path") == ref["path"]:
            waits.append(store.bounded_wait(10))
            raise packs.EvidenceCorrupt("invalid synthetic pack member")
        return member(*args, **kwargs)

    if failure == "none":
        from unittest.mock import patch

        # Without container contention, the pack error remains a plain corruption.
        with patch.object(tss, "_ro_conn", refuse_old), patch.object(packs, "member_bytes", broken_member):
            with pytest.raises(packs.EvidenceCorrupt, match="invalid synthetic pack member"):
                read_actor_source_bytes(_root(ctx), ctx.task_id, ref)
        assert waits == [10]
        return
    patches = [(tss, "_ro_conn", refuse_old)]
    patches += ([(packs, "_own_placements", own), (packs, "_indexed_placements", inspect_index)] if failure == "lookup"
                else [(packs, "member_bytes", broken_member)])
    result, receipt, _ = _apply(ctx, first, note=NOTE2, review_notes=newer, during=patches)
    assert receipt["status"] == "selection_failed" and receipt["retry_later"], receipt
    assert _durable(ctx) == earlier and result[:-1] == first and waits == [0]


@pytest.mark.parametrize("tier", ["name"], indirect=True)
def test_own_folder_local_receipt_survives_a_busy_canonical_promotion_read(tier, harness):
    from ouroboros import observability
    from ouroboros.tools.registry import ToolContext

    original, _ = _three(harness)
    drive, task = original.drive_root, original.task_id
    local = drive / "state" / "headless_tasks" / task / "data"
    ctx = ToolContext(repo_dir=original.repo_dir, drive_root=local, task_id=task, budget_drive_root=str(drive))
    trapped, promote = [], observability.promote_task_source_ref

    def promote_while_held(*args, **kwargs):
        try:
            return _refused(promote, _store_lock(drive, tier))(*args, **kwargs)
        except store.StoreBusy as exc:
            trapped.append(exc.reason)
            raise

    result, receipt, _ = _apply(ctx, _capture(ctx), during=[(observability, "promote_task_source_ref", promote_while_held)])
    assert trapped == ["contention"] and receipt["status"] == "applied" and _durable(ctx)
    notice = _receipts(result)[-1]
    assert notice["receipt_retention_error"].startswith("StoreBusy:")
    local_receipt = json.loads(read_actor_source_bytes(local, task, notice["receipt_source"], retained=False))
    assert local_receipt["receipt"]["selection_fingerprint"] == receipt["selection_fingerprint"]


def test_busy_index_fallback_is_not_just_the_sidecar_gap(harness):
    from ouroboros import evidence_packs as packs
    from tests import _legacy_packs

    ctx, _, first, newer = _first_fold(harness)
    earlier = _durable(ctx)
    path = earlier["source_ref"]["path"]
    assert _legacy_packs.pack_task(_root(ctx), ctx.task_id) is not None
    own, indexed = packs._own_placements, packs._indexed_placements
    busy = _refused(indexed, lambda: store.name_lock(_root(ctx), packs.INDEX_LOCK_NAME, timeout_sec=5))

    def unreadable_own(root, task_id, **kwargs):
        if kwargs.get("rel_path") == path:
            return [], [packs.SidecarCorrupt("synthetic unreadable sidecar")]
        return own(root, task_id, **kwargs)

    def refused_index(root, query, params, **kwargs):
        return (busy if path in params else indexed)(root, query, params, **kwargs)

    result, receipt, _ = _apply(ctx, first, note=NOTE2, review_notes=newer, during=[
        (packs, "_own_placements", unreadable_own), (packs, "_indexed_placements", refused_index)])
    assert receipt["status"] == "selection_failed" and receipt["retry_later"]
    assert result[:-1] == first and _durable(ctx) == earlier


@pytest.mark.parametrize("reason", ["busy", "unreadable"])
def test_translated_container_error_can_have_itself_as_cause(reason, monkeypatch, tmp_path):
    from ouroboros import evidence_packs, task_source_store, task_source_views
    from ouroboros.review_history import read_refusal

    error = evidence_packs.EvidenceUnavailable("synthetic container read refusal", reason=reason)

    def refuse(*args):
        raise error

    monkeypatch.setattr(task_source_store, "get_source_info", refuse)
    with pytest.raises(evidence_packs.EvidenceUnavailable) as caught:
        task_source_views.container_handle_info(tmp_path, "synthetic", "source")
    assert caught.value is error
    assert read_refusal(caught.value) is (error if reason == "busy" else None)


@pytest.mark.parametrize("kind", ["container lock", "sqlite", "permission", "opaque open", "other sqlite"])
def test_checkpoint_write_refusal_keeps_prior_review_selection(harness, kind):
    import sqlite3

    from ouroboros import evidence_packs, task_source_store as tss

    ctx, sub, first, newer = _first_fold(harness)
    earlier, real, readbacks = _durable(ctx), tss.put_source, []
    errors = {"container lock": tss.ContainerLockBusy("held"), "sqlite": sqlite3.OperationalError("database is locked"),
              "permission": PermissionError("read-only folder named locked"),
              "opaque open": store.StoreOpenUnavailable("cannot inspect locked/sources.sqlite"),
              "other sqlite": sqlite3.OperationalError("no such table: locked")}

    def refuse(root, task, path, data, **kwargs):
        if kwargs.get("source_id") == "review-history-view":
            raise errors[kind]
        return real(root, task, path, data, **kwargs)

    read = evidence_packs.handle_bytes

    def observe_readback(root, task, path, **kwargs):
        if "review-history-view" in path and path != earlier["source_ref"]["path"]:
            readbacks.append(store.bounded_wait(10))
        return read(root, task, path, **kwargs)

    result, receipt, _ = _apply(ctx, first, note=NOTE2, review_notes=newer, during=[
        (tss, "put_source", refuse), (evidence_packs, "handle_bytes", observe_readback)])
    assert receipt["status"] == "selection_failed" and _durable(ctx) == earlier and result[:-1] == first
    assert readbacks == {"container lock": [0], "sqlite": [], "permission": [10],
                         "opaque open": [10], "other sqlite": []}[kind]
    retryable = kind in {"container lock", "sqlite"}
    assert receipt.get("retry_later", False) is retryable
    _assert_refusal_notice(_receipts(result)[-1], retryable=retryable)
    assert not sub.calls
