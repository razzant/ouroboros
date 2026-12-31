"""One finished task's call records, written by the product's own writers: every family the fold moves and some it leaves."""
import contextlib
import hashlib
import json
import sqlite3

from ouroboros import call_record_fold, observability, task_source_dense as dense, task_source_store as tss

INVOCATIONS = [f"{index:032x}" for index in range(1, 3)]
#: Families a decision is taken on by their address: they stay files.
DECIDED = ("llm_claudexor_request", "review_seat_outcome")


def written(root, task, *, answers=2):
    """``{card file name: (exact bytes, mtime_ns)}`` of a task's records: requests that share their messages, answers,
    tool calls, a sealed candidate, a safety check, and the cards of ``DECIDED``."""
    messages = [{"role": "user", "content": f"line {index} " + "the same long opening of the talk " * 40} for index in range(4)]
    calls = []
    for index in range(answers):
        messages = [*messages, {"role": "assistant", "content": f"answer {index}"}]
        calls += [(f"llm_{index:032x}_request", "llm_request", {"messages": messages, "model": "m", "tools": []}),
                  (f"llm_{index:032x}_response", "llm_response", {"message": {"content": f"answer {index}"}, "usage": {}}),
                  (f"{index + 100:032x}", "physical_llm_candidate", {"messages": messages, "body": index})]
    for invocation in INVOCATIONS:
        fields = {"tool": "run_command", "invocation_id": invocation, "tool_call_id": f"call-{invocation[-1]}", "task_attempt": 1}
        calls += [(f"tool_dispatch_{invocation}", "tool_dispatch", {"arguments": {"cmd": invocation}, **fields}),
                  (f"tool_call_{invocation}", "tool_call", {"result": f"output of {invocation}", **fields})]
    calls += [("safety_1", "safety_supervisor", {"verdict": "ok"}),
              *((f"{family}_1", family, {"decided": family}) for family in DECIDED)]
    for call_id, call_type, payload in calls:
        fields = {key: payload[key] for key in ("tool", "invocation_id", "tool_call_id", "task_attempt") if key in payload}
        observability.persist_call(root, task_id=task, call_id=call_id, call_type=call_type, payload=payload, manifest=fields)
    folder = observability.call_manifest_directory(root, task)
    return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in folder.iterdir()}


def bodies(root, task):
    """``{row: (facts, digest of its bytes)}`` of the task's call container, read through the store."""
    place = tss.call_container_path(root, task)
    return {row["path"]: ({key: row[key] for key in ("category", "source_id", "sha256", "size", "stored_at")},
                          hashlib.sha256(tss.get_source_bytes(root, task, row["path"], container_path=place)).hexdigest())
            for row in tss.list_sources(root, task, container_path=place)}


def reference(root, task, name, raw):
    return {"path": str(observability.call_manifest_directory(root, task) / name), "call_id": json.loads(raw)["call_id"],
            "sha256": hashlib.sha256(raw).hexdigest()}


def is_dense(root, task):
    with contextlib.closing(sqlite3.connect(tss.call_container_path(root, task))) as conn:
        return dense.here(conn)


def folded(root, task, **options):
    """The task's records in their dense form; what ``written`` gave."""
    cards = written(root, task, **options)
    answer, _ = call_record_fold.fold(root, task)
    assert answer == "folded"
    return cards
