"""Observed row windows, correction identity, and archive-cursor recovery."""
import json
from unittest.mock import Mock

import pytest

from ouroboros import subagent_metrics as metrics
from ouroboros.utils import append_jsonl


def event(producer="one", **fields):
    return {"row_id": "worker", "row_identity": {"kind": "api_model", "target_id": "test/model"},
            "producer_id": producer, "purpose": "review", "ts": "2026-10-22T00:00:00Z",
            "dispatched": True, "terminal": True, "answer_received": True, "usable_verdict": True,
            "interrupted": False, "duration_sec": 2, "source_refs": [{"call_id": producer}], **fields}


def row(root):
    return metrics.read(root, "worker")["rows"][0]


def test_pending_received_malformed_usable_silence_and_interruption_are_separate(tmp_path):
    values = [event("pending", terminal=False, answer_received=None, usable_verdict=False, duration_sec=None),
              event("malformed", usable_verdict=False), event("valid"),
              event("silent", answer_received=False, usable_verdict=False),
              event("interrupted", answer_received=False, usable_verdict=False, interrupted=True),
              event("unsent", dispatched=False, answer_received=False, usable_verdict=False, duration_sec=None)]
    for value in values:
        metrics.publish(tmp_path, value)
    facts = row(tmp_path)
    assert {key: facts[key] for key in metrics.COUNTS} == {
        "dispatched": 5, "terminal": 5, "answer_received": 2, "usable_verdict": 1,
        "no_answer": 1, "pending": 1, "interrupted": 1}
    assert facts["denominators"]["non_interrupted_terminal_dispatches"] == 3
    assert facts["duration_samples"] == {"count": 4, "sum_sec": 8}
    assert facts["quota"]["state"] == "unknown"


def test_replay_and_late_answer_replace_the_same_producer(tmp_path):
    first = event(terminal=False, answer_received=None, usable_verdict=False, duration_sec=None)
    metrics.publish(tmp_path, first)
    assert row(tmp_path)["pending"] == 1
    metrics.publish(tmp_path, first)
    assert row(tmp_path)["observations"] == 1
    metrics.publish(tmp_path, event(duration_sec=4))
    metrics.publish(tmp_path, event(duration_sec=4))
    metrics.publish(tmp_path, first)  # an old pending replay cannot erase settlement
    facts = row(tmp_path)
    assert (facts["pending"], facts["usable_verdict"], facts["observations"]) == (0, 1, 1)
    assert facts["duration_samples"] == {"count": 1, "sum_sec": 4}


def test_late_answer_corrects_silence_without_a_second_dispatch(tmp_path):
    metrics.publish(tmp_path, event(answer_received=False, usable_verdict=False))
    assert row(tmp_path)["no_answer"] == 1
    metrics.publish(tmp_path, event())
    facts = row(tmp_path)
    assert (facts["no_answer"], facts["dispatched"], facts["usable_verdict"]) == (0, 1, 1)


def test_failed_append_keeps_known_gap_until_that_producer_is_replayed(tmp_path, monkeypatch):
    metrics.publish(tmp_path, event())
    with monkeypatch.context() as broken:
        broken.setattr(metrics, "append_jsonl", lambda *a, **kw: False)
        metrics.publish(tmp_path, event("missing"))
    metrics.publish(tmp_path, event("another"))
    assert row(tmp_path)["coverage"]["state"] == "partial"
    assert row(tmp_path)["coverage"]["missing_publications"] == 1
    metrics.publish(tmp_path, event("missing"))
    assert row(tmp_path)["coverage"]["state"] == "observed_window"
    assert row(tmp_path)["dispatched"] == 3


def test_purpose_and_execution_identity_partition_same_saved_row(tmp_path):
    metrics.publish(tmp_path, event("review"))
    metrics.publish(tmp_path, event("plan", purpose="plan"))
    metrics.publish(tmp_path, event("exec", purpose="execution"))
    metrics.publish(tmp_path, event("changed", row_identity={"kind": "api_model", "target_id": "other/model"}))
    facts = metrics.read(tmp_path, "worker")
    assert len(facts["rows"]) == 4
    assert len(metrics.read(tmp_path, "worker", row_identity=event()["row_identity"], purpose="review")["rows"]) == 1
    assert all(value["observations"] == 1 for value in facts["rows"])


def test_same_producer_cannot_change_its_execution_identity(tmp_path):
    metrics.publish(tmp_path, event())
    metrics.publish(tmp_path, event(row_identity={"kind": "api_model", "target_id": "different"}))
    facts = metrics.read(tmp_path, "worker")
    assert facts["coverage"]["state"] == "unknown"
    assert len(facts["rows"]) == 1
    assert facts["rows"][0]["row_identity"] == event()["row_identity"]


def test_model_rounds_write_no_rows_and_an_older_call_line_keeps_the_stored_attempts(tmp_path):
    """The fold keeps nothing per model call: a suffix of rounds and errors changes no row, and a replayed line of
    a call measured before its reference named its attempts takes them from the stored producer."""
    from ouroboros import store

    usage_ref = {"ledger_attempt_ids": ["first", "second"], "observed_attempt_id": "second"}
    call = event("call:c", purpose="execution", task_id="task",
                 actor={"id": "call:c", "task_id": "task", "kind": "api_call", "usage_ref": usage_ref})
    metrics.publish(tmp_path, call)

    def rows():
        with store.open_store(tmp_path, write=False) as txn:
            return txn.conn.execute("SELECT set_name, id, facts FROM obligations ORDER BY set_name, id").fetchall()

    before = [tuple(found) for found in rows()]
    assert json.loads(dict(((name, key), facts) for name, key, facts in before)[
        (metrics.PRODUCERS, "call:c")])["actor"]["usage_ref"] == usage_ref
    older = {**call, "type": metrics.EVENT, "actor": {key: value for key, value in call["actor"].items() if key != "usage_ref"}}
    for line in ({"type": "llm_round", "llm_call_id": "c", "task_id": "task", "ledger_attempt_ids": ["second"],
                  "physical_attempt_id": "second"},
                 {"type": "llm_api_error", "llm_call_id": "c", "task_id": "task", "ledger_attempt_ids": ["first"]}, older):
        append_jsonl(tmp_path / "logs/events.jsonl", line)
    assert metrics.catch_up(tmp_path)
    assert [tuple(found) for found in rows()] == before


def test_retired_rows_go_one_batch_per_child_run_never_wait_and_nothing_else_goes(tmp_path, monkeypatch):
    """The per-call join rows and the per-task copies leave one short batch per run of the job, only in the child:
    the server's look never reads or spawns for them, a held store removes nothing and the fold still runs, rows an
    older body writes again are removed again, a boot removes nothing, and the neighbours stay."""
    import contextlib
    import sqlite3
    from ouroboros import maintenance, maintenance_jobs, obligations, store
    from ouroboros.store_import import ensure_current_store

    metrics.publish(tmp_path, event())
    retired = [("subagent_metric_call_sources", f"c{n}") for n in range(3)] + [
        (metrics.set_name("swarm_actors", task), f"p{n}") for task in ("a", "b") for n in range(2)] + [
        (name, "left") for name in obligations.RETIRED_SETS]
    with store.open_store(tmp_path, write=True) as txn:
        for name, key in retired + [("swarm_actorsX", "x"), ("swarm_actors.", "dot"), ("swarm_actors,", "comma"),
                                    (metrics.set_name("swarm_waits", "a"), "w")]:
            txn.put_row(name, key, {"key": key})

    def rows():
        with store.open_store(tmp_path, write=False) as txn:
            return {tuple(found) for found in txn.conn.execute("SELECT set_name, id FROM obligations")}

    def due(child):
        return metrics.job_due(tmp_path, maintenance_jobs.job(tmp_path, metrics.JOB) or {}, {}, child)

    ensure_current_store(tmp_path, with_children=False)
    metrics.publish(tmp_path, event("another"))
    assert maintenance_jobs.job(tmp_path, metrics.JOB)["state"] == "done"
    assert set(retired) <= rows() and due(True) and not due(False), "a boot removes nothing; the child's question only"
    monkeypatch.setattr(metrics, "RETIRE_BATCH", 2)
    append_jsonl(tmp_path / "logs/events.jsonl", {"type": metrics.EVENT, **event("held")})

    @contextlib.contextmanager
    def busy():
        with contextlib.closing(sqlite3.connect(store.store_path(tmp_path), isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            finally:
                conn.execute("ROLLBACK")

    remover = metrics.retire_rows

    def held(root):
        with busy():
            return remover(root)

    monkeypatch.setattr(metrics, "retire_rows", held)
    assert metrics.run_job(tmp_path, lambda: False)["items"] == 0 and set(retired) <= rows()
    assert row(tmp_path)["observations"] == 3, "a held store removes nothing, raises nothing, and the fold runs"
    kept = rows() - set(retired)
    monkeypatch.setattr(metrics, "retire_rows", remover)
    assert metrics.run_job(tmp_path, lambda: False) == {"state": "done", "items": 2}
    assert len(set(retired) & rows()) == len(retired) - 2 and due(True) and not due(False), "one batch per run"
    with store.open_store(tmp_path, write=True) as txn:
        maintenance_jobs.record_in(txn, metrics.JOB, state="failed", source=metrics._source_stamp(tmp_path))
    assert due(True) and not due(False), "a failed row with rows left is due for the child only"
    for _ in range(3 + len(obligations.RETIRED_SETS)):
        maintenance.run_job(tmp_path, metrics.JOB)
    assert rows() == kept and not due(True) and not due(False)
    assert maintenance.run_job(tmp_path, metrics.JOB) is None
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_row(metrics.set_name("swarm_actors", "a"), "again", {})
    assert due(True)
    maintenance.run_job(tmp_path, metrics.JOB)
    assert rows() == kept


def test_cursor_recovers_missed_publication_rotation_and_passive_reads(tmp_path, monkeypatch):
    from ouroboros import swarm_rollup
    metrics.publish(tmp_path, event())
    archive = tmp_path / "archive/events_20261022T000000.jsonl"
    archive.parent.mkdir()
    (tmp_path / "logs/events.jsonl").rename(archive)
    append_jsonl(tmp_path / "logs/events.jsonl", {"type": metrics.EVENT, **event("two")})
    decode = Mock(wraps=swarm_rollup.json.loads)
    monkeypatch.setattr(swarm_rollup, "json", type("Decoder", (), {"loads": staticmethod(decode)}))
    metrics.catch_up(tmp_path)
    assert decode.call_count == 1 and row(tmp_path)["dispatched"] == 2
    decode.reset_mock()
    metrics.catch_up(tmp_path)
    assert decode.call_count == 0
    monkeypatch.setattr(swarm_rollup, "fold_event_suffix", lambda *args: pytest.fail("inspection scanned history"))
    assert row(tmp_path)["dispatched"] == 2


def test_torn_shortened_and_malformed_sources_do_not_fabricate_coverage(tmp_path):
    metrics.publish(tmp_path, event())
    path = tmp_path / "logs/events.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps({"type": metrics.EVENT, **event("two")}))
    metrics.catch_up(tmp_path)
    assert row(tmp_path)["dispatched"] == 1
    assert row(tmp_path)["coverage"]["stream"] == "incomplete"
    with path.open("a") as stream:
        stream.write("\n")
    metrics.catch_up(tmp_path)
    assert row(tmp_path)["coverage"]["stream"] == "complete"
    assert row(tmp_path)["dispatched"] == 2
    with path.open("a") as stream:
        stream.write(json.dumps({"type": metrics.EVENT, **event("three")}) + "\nbroken\n")
    with pytest.raises(ValueError):
        metrics.catch_up(tmp_path)
    assert row(tmp_path)["dispatched"] == 2  # whole suffix rolled back
    assert row(tmp_path)["coverage"]["state"] == "unknown"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="shortened"):
        metrics.catch_up(tmp_path)
    assert row(tmp_path)["dispatched"] == 2
    assert "rate" not in json.dumps(row(tmp_path))
