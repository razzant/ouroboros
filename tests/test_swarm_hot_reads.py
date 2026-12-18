"""Writer work stays addressed; compatibility observations do not invent task rows."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import store, swarm_rollup, task_store
from ouroboros.swarm_receipt import publish
from ouroboros.swarm_receipt_sources import tree_inputs
from ouroboros.task_finalization import build_swarm_efficiency
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.utils import append_jsonl
from tests._store_shared import seed_result


@pytest.mark.parametrize("damaged", [False, True])
def test_child_receipt_writes_leave_legacy_catchup_to_an_explicit_read(tmp_path, monkeypatch, damaged):
    log = tmp_path / "logs/events.jsonl"
    append_jsonl(log, {"type": "swarm_fanout", "parent_task_id": "root", "task_ids": ["child"],
                       "requested_count": 1})
    legacy = {"source_root": str(tmp_path.resolve()), "through": log.stat().st_size,
              "fanout_count": 1, "requested_count": 1, "child_ids": ["child"], "lanes_requested": []}
    seed_result(tmp_path, "root", {"status": "completed", "swarm_fanout_rollup": legacy,
                                  "swarm_receipt": {"revision": 1}})
    seed_result(tmp_path, "child", {"status": "completed", "parent_task_id": "root", "root_task_id": "root"})
    with log.open("a") as handle:
        handle.write((json.dumps({"type": "foreign", "pad": "y" * 400}) + "\n") * 2000)
        if damaged:
            handle.write('{"type": "torn"\n')
    append_jsonl(log, {"type": "swarm_fanout", "parent_task_id": "root", "task_ids": ["missing-child"],
                       "requested_count": 1})
    decode = Mock(wraps=json.loads)
    snapshot = Mock(wraps=swarm_rollup.JsonlChainSnapshot)
    monkeypatch.setattr(swarm_rollup, "json", SimpleNamespace(loads=decode))
    monkeypatch.setattr(swarm_rollup, "JsonlChainSnapshot", snapshot)
    for attempt in range(3):
        write_task_result(tmp_path, "child", "completed", late_note=str(attempt))
        assert decode.call_count == snapshot.call_count == 0
        root = load_task_result(tmp_path, "root", strict=True)
        assert root["swarm_fanout_rollup"] == legacy
        receipt = root["swarm_receipt"]
        assert receipt["state"] == "provisional"
        assert receipt["coverage"]["tree"] == "unknown"
        assert "fanout_history_unavailable" in receipt["coverage"]["gaps"]
    if damaged:
        with pytest.raises(ValueError):
            swarm_rollup.load_swarm_rollup(tmp_path, "root")
        assert load_task_result(tmp_path, "root")["swarm_fanout_rollup"] == legacy
    else:
        facts = swarm_rollup.load_swarm_rollup(tmp_path, "root")
        assert facts["fanout_count"] == facts["requested_count"] == 2
        assert facts["child_ids"] == ["child", "missing-child"]
    assert decode.call_count == 2001 and snapshot.call_count == 1
    decode.reset_mock()
    snapshot.reset_mock()
    receipt = publish(tmp_path, "root")
    assert decode.call_count == snapshot.call_count == 0
    expected_gap = "fanout_history_unavailable" if damaged else "missing_child_results"
    assert expected_gap in receipt["coverage"]["gaps"]


@pytest.mark.parametrize("history", ["event", "empty", "unreadable"])
def test_missing_parent_observes_available_history_without_creating_result(tmp_path, monkeypatch, history):
    log = tmp_path / "logs/events.jsonl"
    if history != "absent":
        log.parent.mkdir()
        log.write_text(('{"type":"swarm_fanout","parent_task_id":"root","task_ids":["child"]}\n'
                        if history in {"event", "unreadable"} else '{"type":' if history == "torn" else ""))
    if history == "unreadable":
        monkeypatch.setattr(swarm_rollup, "JsonlChainSnapshot", Mock(side_effect=OSError("denied")))
    result = build_swarm_efficiency(SimpleNamespace(drive_root=tmp_path), {
        "id": "root", "metadata": {"subagents_mode": "swarm"}})
    if history == "event":
        assert result["subagent_count"] == result["fanout_count"] == 1
    elif history == "empty":
        assert result == {"intent_source": "swarm", "planned": None, "observed_started": 0,
                          "status": "no_fanout_observed"}
    else:
        assert result is None
    assert load_task_result(tmp_path, "root", strict=True) is None
    coverage = tree_inputs(tmp_path, "root")["coverage"]
    assert coverage["tree"] == "unknown"
    assert {"root_result_absent", "fanout_history_unavailable"} <= set(coverage["gaps"])


@pytest.mark.parametrize("admitted", [False, True])
def test_ordinary_update_reuses_the_current_body_for_basis_selection(tmp_path, monkeypatch, admitted):
    if admitted:
        write_task_result(tmp_path, "root", "running", result="body:" + "x" * 100_000)
    else:
        seed_result(tmp_path, "root", {"status": "running", "result": "body:" + "x" * 100_000})
    queries = []
    execute = store._StoreConnection.execute
    decode = Mock(wraps=swarm_rollup.loads)

    def query(conn, sql, *args, **kwargs):
        if sql.startswith("SELECT body FROM task_bodies WHERE task_id="):
            queries.append(sql)
        return execute(conn, sql, *args, **kwargs)

    monkeypatch.setattr(store._StoreConnection, "execute", query)
    monkeypatch.setattr(swarm_rollup, "loads", decode)
    task_store.patch_document(tmp_path, "root", lambda current: {**current, "late_note": "kept"})
    assert len(queries) == 1
    assert decode.call_count == 0
    assert load_task_result(tmp_path, "root")["late_note"] == "kept"


def test_direct_store_selects_its_current_basis_again_after_each_write(tmp_path):
    """Direct upserts may carry a stale or absent base; they have no held current document."""
    write_task_result(tmp_path, "root", "running")
    stale = load_task_result(tmp_path, "root")
    base = {**stale["swarm_fanout_rollup"], "fanout_count": 1, "requested_count": 1, "child_ids": ["child"]}
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({**stale, "swarm_fanout_rollup": base, "swarm_fanout_basis": {"base": base}})
        txn.store_task(dict(stale))
        txn.store_task({"task_id": "root", "status": "running"})
        assert txn.load("root")["swarm_fanout_rollup"] == base
    assert swarm_rollup.load_swarm_rollup(tmp_path, "root")["fanout_count"] == 1


@pytest.mark.parametrize("failed", ["record", "log"])
def test_fanout_record_and_diagnostic_fail_independently(tmp_path, monkeypatch, failed):
    from ouroboros.tools import control_scheduling

    write_task_result(tmp_path, "root", "running")
    if failed == "record":
        monkeypatch.setattr(swarm_rollup, "record_swarm_fanout", Mock(side_effect=OSError("record refused")))
    else:
        monkeypatch.setattr(control_scheduling, "append_jsonl", Mock(side_effect=OSError("log refused")))
    control_scheduling._emit_swarm_fanout(
        SimpleNamespace(drive_logs=lambda: tmp_path / "logs"), parent_task_id="root", root_task_id="root",
        depth=1, task_group_id="", task_ids=["child"], role="researcher", requested_model_lane="auto",
        objective="Independent emission channels", emitted_live=True)
    if failed == "record":
        event = json.loads((tmp_path / "logs/events.jsonl").read_text())
        assert event["task_ids"] == ["child"] and event["event_id"].startswith("swarm:")
    else:
        facts = swarm_rollup.load_swarm_rollup(tmp_path, "root")
        assert facts["fanout_count"] == 1 and facts["child_ids"] == ["child"]


def test_unavailable_fanout_still_publishes_other_known_receipt_facts(tmp_path):
    seed_result(tmp_path, "root", {"status": "completed", "result": "retained answer"})
    seed_result(tmp_path, "child", {"status": "completed", "root_task_id": "root", "parent_task_id": "root"})
    assert build_swarm_efficiency(SimpleNamespace(drive_root=tmp_path), {"id": "root"}) is None
    row = load_task_result(tmp_path, "root")
    assert row["result"] == "retained answer" and "swarm_fanout_rollup" not in row
    receipt = row["swarm_receipt"]
    assert receipt["state"] == "provisional"
    assert "fanout_history_unavailable" in receipt["coverage"]["gaps"]
    assert {actor["task_id"] for actor in receipt["actor_intervals"]} == {"root", "child"}
    assert not (tmp_path / "logs/events.jsonl").exists()
    assert not (tmp_path / "state/usage.sqlite").exists()
    assert build_swarm_efficiency(SimpleNamespace(drive_root=tmp_path), {"id": "root"}) is None


def _list_trace_refs(count):
    def manifest(call_id, i):
        return {"path": f"observability/calls/{call_id}.json", "call_id": call_id, "sha256": f"{i:064x}"}

    return {
        "execution_id": "exec-root", "forced_finalization": {
            "source": "provider_outcome_unknown_no_resend", "control_reason": "owner_requested_finalization",
        },
        "llm_call_refs": [{"llm_call_id": f"llm-{i}", "execution_id": "exec-root", "round": i,
                           "model": "fixture-model", "usable_solve_response": True,
                           "manifest_ref": manifest(f"llm-{i}", i)} for i in range(count)],
        "tool_call_refs": [{"call_id": f"tool-{i}", "manifest_ref": manifest(f"tool-{i}", count + i)}
                           for i in range(count)],
    }


def test_public_list_summarizes_published_receipts_before_copying(tmp_path, monkeypatch):
    from ouroboros import delegate_custody, outcomes, swarm_receipt_sources
    from ouroboros.gateway import tasks

    unknown = {"swarm_fanouts": "owner's nested field", "swarm_fanout_basis": ["also owner data"],
               "trace_refs": {"label": "owner data"}}
    write_task_result(tmp_path, "root", "completed", result="answer", owner_extension=unknown,
                      swarm_efficiency={"subagent_count": 1}, swarm_comparison="Authored comparison")
    swarm_rollup.record_swarm_fanout(tmp_path, {"event_id": "swarm:one", "type": "swarm_fanout",
        "parent_task_id": "root", "task_ids": ["child"], "requested_count": 1})
    request = SimpleNamespace(path_params={"task_id": "root"},
                              app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)))
    clone = Mock(wraps=outcomes.public_task_result)
    monkeypatch.setattr(outcomes, "public_task_result", clone)
    monkeypatch.setattr(tasks, "public_task_result", clone)  # also catch a clone at the old call site
    lengths, revisions = [], []
    for attempt_count in (10, 300):
        trace_refs = _list_trace_refs(attempt_count)
        loop_outcome = {"trace_refs": _list_trace_refs(attempt_count + 1), "usage": {"total_rounds": 9}}
        task_store.patch_document(tmp_path, "root", lambda row: {
            **row, "trace_refs": trace_refs, "loop_outcome": loop_outcome,
        })
        usage = [{"attempt_id": f"attempt-{i}", "task_id": "root", "physical_context": {"trace": "x" * 1024}}
                 for i in range(attempt_count)]
        monkeypatch.setattr(swarm_receipt_sources, "_usage", lambda *_: (usage, "unknown"))
        receipt = publish(tmp_path, "root")
        assert len(receipt["cost"]["attempts"]) == len(receipt["supervisor_context_pressure"]) == attempt_count
        if attempt_count == 300:
            task_store.patch_document(tmp_path, "root", lambda row: {**row, "swarm_receipt": {
                **row["swarm_receipt"], "future_evidence": {"rows": ["y" * 50_000]},
            }})
        stored = load_task_result(tmp_path, "root")
        revisions.append(receipt["revision"])
        summary = {"summary_only": True, "detail_task_id": "root", "state": receipt["state"],
                   "revision": receipt["revision"], "coverage": {"tree": receipt["coverage"]["tree"],
                   "actors_observed": receipt["coverage"]["actors_observed"]}, "refused_starts_count": 0}
        for wanted in (set(), {"completed"}):
            clone.reset_mock()
            listed = tasks._tasks_list_payload(tmp_path, wanted, 50, False)["tasks"][0]
            clone.assert_called_once()
            assert clone.call_args.args[0]["swarm_receipt"] == summary
            assert "swarm_comparison" not in clone.call_args.args[0]
            assert {"trace_refs", "loop_outcome"}.isdisjoint(clone.call_args.args[0])
            assert {"trace_refs", "loop_outcome"}.isdisjoint(listed)
            assert listed["swarm_receipt"] == summary and listed["swarm_comparison_omitted"] is True
            lengths.append(len(json.dumps(listed)))
        detail = json.loads(tasks._task_get_response(request).body)
        for public in (listed, detail):
            assert "swarm_fanouts" not in public and "swarm_fanout_basis" not in public
            assert "swarm_fanout_rollup" not in public
            assert public["owner_extension"] == unknown
            assert public["swarm_efficiency"] == stored["swarm_efficiency"]
            assert public["result"] == "answer"
        assert detail["swarm_receipt"] == stored["swarm_receipt"]
        assert detail["swarm_comparison"] == stored["swarm_comparison"] == "Authored comparison"
        assert detail["trace_refs"] == stored["trace_refs"] == trace_refs
        assert detail["loop_outcome"] == stored["loop_outcome"] == loop_outcome
        assert "swarm_fanout_rollup" in stored and load_task_result(tmp_path, "root") == stored
    assert len(set(lengths)) == 1
    assert revisions[1] == revisions[0] + 1
    assert swarm_rollup.load_swarm_rollup(tmp_path, "root")["fanout_count"] == 1

    assert delegate_custody.record_start_requested(tmp_path, task_id="root", root_task_id="root",
                                                   invocation_id="refused", request={"prompt": "fixture"})
    assert delegate_custody.emit(tmp_path, delegate_custody.START_FAILED, {
        "task_id": "root", "invocation_id": "refused", "definite": True, "reason": "engine_refused",
    })
    receipt = publish(tmp_path, "root")
    listed = tasks._tasks_list_payload(tmp_path, {"completed"}, 50, False)["tasks"][0]["swarm_receipt"]
    assert listed["revision"] == receipt["revision"] > revisions[1]
    assert listed["refused_starts_count"] == len(receipt["refused_starts"]) == 1


@pytest.mark.parametrize("carrier", ["trace_refs", "loop_outcome"])
def test_public_list_skips_trace_carriers_without_swarm_evidence(tmp_path, monkeypatch, carrier):
    from ouroboros import outcomes
    from ouroboros.gateway import tasks

    trace_refs = _list_trace_refs(10)
    evidence = trace_refs if carrier == "trace_refs" else {"trace_refs": trace_refs, "usage": {"total_rounds": 9}}
    seed_result(tmp_path, "root", {"status": "completed", "result_status": "partial", "result": "answer",
                                  carrier: evidence})
    request = SimpleNamespace(path_params={"task_id": "root"},
                              app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)))
    stored = load_task_result(tmp_path, "root")
    clone = Mock(wraps=outcomes.public_task_result)
    monkeypatch.setattr(outcomes, "public_task_result", clone)
    monkeypatch.setattr(tasks, "public_task_result", clone)
    for wanted in (set(), {"completed"}):
        clone.reset_mock()
        [listed] = tasks._tasks_list_payload(tmp_path, wanted, 50, False)["tasks"]
        clone.assert_called_once()
        assert {"trace_refs", "loop_outcome"}.isdisjoint(clone.call_args.args[0])
        assert {"swarm_receipt", "trace_refs", "loop_outcome", "result_status"}.isdisjoint(listed)
        assert listed["result"] == "answer"
        assert listed["outcome_axes"]["execution"]["status"] == "degraded"
    detail = json.loads(tasks._task_get_response(request).body)
    assert detail[carrier] == stored[carrier] == evidence
    assert detail["outcome_axes"] == listed["outcome_axes"]
    assert load_task_result(tmp_path, "root") == stored


def test_a_delegated_run_child_is_collected_by_its_run_actor_and_an_unknown_one_stays_missing(tmp_path):
    """A delegated run's fan-out names its run id: its custody row is the collected child; an absent run is a gap."""
    from ouroboros import delegate_custody_current as current

    write_task_result(tmp_path, "root", "completed", result="answer")
    swarm_rollup.record_swarm_fanout(tmp_path, {"event_id": "swarm:run", "type": "swarm_fanout",
        "parent_task_id": "root", "task_ids": ["run-1"], "requested_count": 1})
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_custody("run-1", {"run_id": "run-1", "task_id": "root", "settled": True}, state=current.CLOSED)
    collected = tree_inputs(tmp_path, "root")
    assert any(actor["id"] == "run:run-1" and actor["collected"] for actor in collected["actors"])
    assert "missing_child_results" not in collected["coverage"]["gaps"]
    swarm_rollup.record_swarm_fanout(tmp_path, {"event_id": "swarm:gone", "type": "swarm_fanout",
        "parent_task_id": "root", "task_ids": ["run-gone"], "requested_count": 1})
    assert "missing_child_results" in tree_inputs(tmp_path, "root")["coverage"]["gaps"]


@pytest.mark.parametrize("children", [42, ["known-child", {"damaged": "child"}]])
def test_unreadable_legacy_children_keep_receipt_unknown(tmp_path, children):
    seed_result(tmp_path, "root", {"status": "completed", "swarm_fanout_rollup": {"child_ids": children}})
    receipt = publish(tmp_path, "root")
    assert receipt["state"] == "provisional"
    assert "fanout_history_unavailable" in receipt["coverage"]["gaps"]
    if isinstance(children, list):
        assert "missing_child_results" in receipt["coverage"]["gaps"]
