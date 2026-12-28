"""#496: a completed child stays visible while its parent still is.

The window's recency floor was used as a PROXY for "does this child belong to a
topology the window can still describe". It never was one: a root that keeps
producing telemetry pushes the floor past its own children's finished lifecycle
rows, so every rebuild (restart, panel reopen, reconnect) dropped the completed
children of a STILL-RUNNING parent and de-roled their chat finals — the swarm
looked like it never happened. These tests pin the honest predicate from the
2026-08-23 liveness doctrine instead: a child row is anchored when the child is
itself active, OR its parent is represented among the rows the response emits,
OR the parent is alive. The anti-zombie guarantee the floor was written for (an
ABSENT, dead-or-unknown parent) is pinned by the negative cases below.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.store_import import ensure_current_store
from tests._dialogue import healthy_main_fixture  # noqa: F401 -- the "healthy_main" fixture
from tests._store_shared import seed_result

ROOT_FLOOD = 70  # > the default n_progress=60, so the floor lands past the children


def _run_full(tmp_path, params=None):
    endpoint = make_chat_history_endpoint(tmp_path)
    resp = asyncio.run(endpoint(SimpleNamespace(query_params=params or {})))
    return json.loads(resp.body.decode("utf-8"))


def _run(tmp_path, params=None):
    return _run_full(tmp_path, params)["messages"]


def _lineage_row(ts, child, ev, *, parent="root", root=None, chat_id=1):
    return json.dumps({
        "ts": ts, "content": f"child {ev}", "task_id": child, "chat_id": chat_id,
        "delegation_role": "subagent", "parent_task_id": parent,
        "root_task_id": root if root is not None else parent, "subagent_event": ev,
    })


def _root_flood(count=ROOT_FLOOD, *, task_id="root", chat_id=1):
    """Fresh non-lineage telemetry from ONE task — this is what sets the floor."""
    return [
        json.dumps({
            "ts": f"2026-06-05T02:{i // 60:02d}:{i % 60:02d}Z",
            "content": f"step-{i}", "task_id": task_id, "chat_id": chat_id,
            "delegation_role": "root",
        })
        for i in range(count)
    ]


def _child_final(ts, child, *, parent="root", chat_id=1, kind=""):
    row = {
        "ts": ts, "direction": "system" if kind else "out", "chat_id": chat_id,
        "text": f"{child} answer", "task_id": child,
        "delegation_role": "subagent", "parent_task_id": parent,
        "root_task_id": parent, "subagent_task_id": child,
    }
    if kind:
        row["type"] = kind
    return json.dumps(row)


def _write(tmp_path, *, chat_lines=(), progress_lines=(), results=None):
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    for name, lines in (("chat.jsonl", chat_lines), ("progress.jsonl", progress_lines)):
        body = "\n".join(lines) + ("\n" if lines else "")
        (logs / name).write_text(body, encoding="utf-8")
    if results:
        results_dir = tmp_path / "task_results"
        results_dir.mkdir(exist_ok=True)
        for task_id, payload in results.items():
            # 7.0 ABI (Q8=B): a stored task row carries its schema marker; the
            # strict loader ignores an unmarked row, so the fixture stamps it.
            seed_result(tmp_path, task_id, {"_schema_version": 1, **payload})


def _496_fixture(tmp_path, root_status, *, chat_id=1):
    """The reported shape: two children finished long before the root's own
    telemetry flood, root still (or only just) settled."""
    chat = [
        _child_final("2026-06-05T00:00:10Z", "child1", chat_id=chat_id),
        _child_final("2026-06-05T00:00:11Z", "child2", chat_id=chat_id),
        _child_final("2026-06-05T00:00:12Z", "child2", chat_id=chat_id,
                     kind="task_summary"),
    ]
    progress = []
    for child, offsets in (("child1", (1, 2, 3)), ("child2", (4, 5, 6))):
        for i, ev in zip(offsets, ("scheduled", "running", "completed")):
            progress.append(
                _lineage_row(f"2026-06-05T00:00:0{i}Z", child, ev, chat_id=chat_id)
            )
    progress += _root_flood(chat_id=chat_id)
    _write(tmp_path, chat_lines=chat, progress_lines=progress, results={
        "root": {"task_id": "root", "status": root_status},
        "child1": {"task_id": "child1", "status": "completed"},
        "child2": {"task_id": "child2", "status": "completed"},
    })


def _child_rows(messages, *, progress):
    return [
        m for m in messages
        if bool(m.get("is_progress")) is progress
        and str(m.get("task_id") or "").startswith("child")
    ]


def test_completed_children_anchor_to_working_represented_root(tmp_path):
    """#496 itself: the root is still Working and its own rows are in the
    window, so its finished children keep their lineage and their closer."""
    _496_fixture(tmp_path, "running")
    for params in ({}, {"n_progress": "5"}):
        payload = _run_full(tmp_path, params)
        messages = payload["messages"]
        lineage = _child_rows(messages, progress=True)
        assert {m["task_id"] for m in lineage} == {"child1", "child2"}
        assert len(lineage) == 6
        assert all(m.get("task_terminal_status") == "completed" for m in lineage)
        finals = _child_rows(messages, progress=False)
        assert len(finals) == 3
        assert all(m.get("parent_task_id") == "root" for m in finals)
        assert all(m.get("delegation_role") == "subagent" for m in finals)
        # The root is NOT terminal: replay must not close its card.
        root_rows = [m for m in messages if m.get("task_id") == "root"]
        assert root_rows and not any("task_terminal_status" in m for m in root_rows)
        assert payload["window"]["complete"] is False
        assert "quota" in payload["window"]["truncated_by"]


def test_completed_children_anchor_to_terminal_but_represented_root(tmp_path):
    """The 'represented' half on its own: a settled parent whose rows are in the
    window keeps its children AND carries its own terminal status, so keeping
    them cannot mint an unfinishable card."""
    _496_fixture(tmp_path, "completed")
    messages = _run(tmp_path)
    lineage = _child_rows(messages, progress=True)
    assert {m["task_id"] for m in lineage} == {"child1", "child2"}
    root_rows = [m for m in messages if m.get("task_id") == "root" and m.get("is_progress")]
    assert root_rows
    assert all(m.get("task_terminal_status") == "completed" for m in root_rows)


def test_children_of_alive_but_unrepresented_root_survive(tmp_path, monkeypatch):
    """The 'alive' half: the flood belongs to an unrelated task, so the parent
    has no emitted row — it is still running, so its child stays. Each
    task_results file is still read exactly once per request."""
    import ouroboros.task_status as ts_mod

    progress = [
        _lineage_row(f"2026-06-05T00:00:0{i}Z", "child", ev)
        for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))
    ]
    progress += _root_flood(task_id="other")
    _write(tmp_path, progress_lines=progress)

    calls: dict = {}

    def fake_load(_dr, tid, **_kw):
        calls[tid] = calls.get(tid, 0) + 1
        return {"status": "running"} if tid == "root" else {"status": "completed"}

    monkeypatch.setattr(ts_mod, "load_effective_task_result", fake_load)

    lineage = [m for m in _run(tmp_path) if m.get("delegation_role") == "subagent"]
    assert len(lineage) == 3
    assert {m["task_id"] for m in lineage} == {"child"}
    assert calls.get("child") == 1
    assert calls.get("root") == 1


def test_absent_terminal_root_children_still_dropped(tmp_path):
    """Anti-zombie preserved: the parent has NO emitted row and is terminal, so
    its old lineage is dropped and no row stands for the parent. The child's
    result ended, so its own final keeps its identity: the client shows that
    child on its own and mints no parent from it (#4549, A5)."""
    progress = [
        _lineage_row(f"2026-06-05T00:00:0{i}Z", "child", ev)
        for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))
    ]
    progress += _root_flood(task_id="other")
    _write(
        tmp_path,
        chat_lines=[_child_final("2026-06-05T00:00:10Z", "child")],
        progress_lines=progress,
        results={
            "root": {"task_id": "root", "status": "completed"},
            "child": {"task_id": "child", "status": "completed"},
        },
    )
    messages = _run(tmp_path)
    assert _child_rows(messages, progress=True) == []
    final = next(m for m in messages if m.get("task_id") == "child")
    assert final["text"] == "child answer"
    assert (final["delegation_role"], final["parent_task_id"]) == ("subagent", "root")
    assert final["task_terminal_status"] == "completed"
    assert not [m for m in messages if m.get("task_id") == "root"], "nothing stands for the absent parent"


def test_absent_unknown_root_children_still_dropped(tmp_path):
    """An unknown parent (result pruned, no rows) is not 'alive' — the child's
    lifecycle is dropped exactly as before, so a pruned swarm cannot resurface;
    the child's own settled final keeps its identity (#4549)."""
    progress = [
        _lineage_row(f"2026-06-05T00:00:0{i}Z", "child", ev)
        for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))
    ]
    progress += _root_flood(task_id="other")
    _write(
        tmp_path,
        chat_lines=[_child_final("2026-06-05T00:00:10Z", "child")],
        progress_lines=progress,
        results={"child": {"task_id": "child", "status": "completed"}},
    )
    messages = _run(tmp_path)
    assert _child_rows(messages, progress=True) == []
    final = next(m for m in messages if m.get("task_id") == "child")
    assert (final["delegation_role"], final["parent_task_id"]) == ("subagent", "root")
    assert not [m for m in messages if m.get("task_id") == "root"]


def _4549_fixture(tmp_path, *, settled=True):
    """The reported shape (#4549): a scheduled root in Main delegated to a reader, which delegated to two more; both
    answered long before the room's newer telemetry set the floor. Every lifecycle row of the tree lies outside the
    read window, the reader (their immediate parent) was cancelled and left no row on the page, and the root's own
    digest is the room's last answer. ``settled=False``: the readers' stored results are gone (a missing outcome)."""
    readers = ("reader1", "reader2")
    tree = {"root_task_id": "root", "delegation_role": "subagent", "subagent_role": "reader"}

    def said(ts, child, text, **kind):
        return json.dumps({"ts": ts, "direction": "out", "chat_id": 1, "task_id": child, "text": text,
                           "subagent_task_id": child, "parent_task_id": "reader", **tree, **kind})

    # Each reader said something early, a typed note and plain words, and neither is its ending.
    chat = [said("2026-06-05T00:00:05Z", "reader1", "reader1 early words", type="proactive_message"),
            said("2026-06-05T00:00:06Z", "reader2", "reader2 early words")]
    chat += [said(f"2026-06-05T00:00:1{i}Z", child, f"{child} full working report\n\n" + "finding " * 400)
             for i, child in enumerate(readers)]
    chat.append(json.dumps({"ts": "2026-06-05T00:00:20Z", "direction": "out", "chat_id": 1, "task_id": "root",
                            "text": "The digest.", "delegation_role": "root", "root_task_id": "root"}))
    results = {"root": {"task_id": "root", "status": "completed", "delegation_role": "root"},
               "reader": {"task_id": "reader", "status": "cancelled", "parent_task_id": "root", **tree}}
    if settled:
        results.update({child: {"task_id": child, "status": "completed", "parent_task_id": "reader", **tree}
                        for child in readers})
    _write(tmp_path, chat_lines=chat, progress_lines=_root_flood(task_id="other"), results=results)


def _reader_ended_quietly(messages):
    """The readers' parent stands by its stored ending alone, and no lifecycle row of the tree came back."""
    [parent] = [m for m in messages if m.get("task_id") == "reader"]
    assert (parent["system_type"], parent["parent_task_id"], parent["task_terminal_status"], parent["outcome_phase"]) == (
        "task_evidence", "root", "cancelled", "cancelled")
    assert not [m for m in messages if m.get("is_progress") and m.get("task_id") in {"reader", "reader1", "reader2"}]


def test_settled_readers_of_a_quiet_parent_keep_their_whole_reports_under_its_own_ending(tmp_path):
    """#4549: the readers' reports are their own words to their parent. Each keeps its whole text and its lineage, so
    the client places it in that reader's own card, never as an assistant bubble or a new message. Their parent, a helper
    of the root this page shows, has no row of its own here: one evidence row states its stored ending, so its card can
    only say Stopped, never Working, and no lifecycle row returns. The root's digest stays the one answer."""
    _4549_fixture(tmp_path)
    payload = _run_full(tmp_path)
    messages = payload["messages"]
    reports = [m for m in messages if m.get("task_id") in {"reader1", "reader2"} and "report" in m["text"]]
    assert [m["task_id"] for m in reports] == ["reader1", "reader2"]
    # Early words keep their speaker too, and none of them is taken for the reader's ending.
    early = [m for m in messages if str(m.get("text")).endswith("early words")]
    assert [(m["task_id"], m["system_type"], m["delegation_role"], m["parent_task_id"]) for m in early] == [
        ("reader1", "proactive_message", "subagent", "reader"), ("reader2", "", "subagent", "reader")]
    assert not [m for m in early if "task_terminal_status" in m or m.get("outcome_final")]
    for report in reports:
        assert report["text"] == f"{report['task_id']} full working report\n\n" + "finding " * 400
        assert (report["delegation_role"], report["parent_task_id"], report["root_task_id"],
                report["subagent_task_id"], report["subagent_role"]) == (
            "subagent", "reader", "root", report["task_id"], "reader")
        assert report["task_terminal_status"] == "completed"
        assert not report["is_progress"]
    _reader_ended_quietly(messages)
    [digest] = [m for m in messages if m.get("task_id") == "root"]
    assert (digest["text"], digest["delegation_role"]) == ("The digest.", "root")
    assert payload["window"]["latest_message"]["history_id"] == digest["history_id"], "a report is no new message"


def test_a_child_without_a_stored_ending_keeps_its_own_words_unfinished(tmp_path):
    """A missing outcome is no ending, and the row's own recorded lineage is no guess (no result lends one): each reader
    whose stored result is gone keeps its identity, so its words stay in its own card, and its plain words say no
    confirmed ending (``task_phase: unfinished``) instead of being called done. Its typed note keeps its own kind. Their
    parent comes by its own stored ending, no lifecycle row returns, and the root's digest stays the newest message."""
    _4549_fixture(tmp_path, settled=False)
    payload = _run_full(tmp_path)
    messages = payload["messages"]
    rows = [m for m in messages if m.get("task_id") in {"reader1", "reader2"}]
    assert [(m["task_id"], m["system_type"], m.get("task_phase")) for m in rows] == [
        ("reader1", "proactive_message", None), ("reader2", "", "unfinished"),
        ("reader1", "", "unfinished"), ("reader2", "", "unfinished")]
    for row in rows:
        assert (row["delegation_role"], row["parent_task_id"], row["subagent_task_id"]) == (
            "subagent", "reader", row["task_id"])
        assert not row["is_progress"] and "task_terminal_status" not in row and not row.get("outcome_final")
    assert [row["text"].split("\n")[0] for row in rows if "report" in row["text"]] == [
        "reader1 full working report", "reader2 full working report"]
    _reader_ended_quietly(messages)
    [digest] = [m for m in messages if m.get("task_id") == "root"]
    assert payload["window"]["latest_message"]["history_id"] == digest["history_id"]


def test_a_represented_intermediate_keeps_its_stopped_childs_only_row(tmp_path):
    """#4549: an intermediate's own report keeps the lineage it was written with at any age, so it places that
    intermediate's card; the child it stopped keeps its one lifecycle row under it, as under any task the page
    represents. The settled root has no row on the page and nothing stands for it."""
    meta = {"delegation_role": "subagent", "root_task_id": "root"}
    _write(tmp_path, chat_lines=[_child_final("2026-06-05T00:00:10Z", "mid")],
           progress_lines=[_lineage_row("2026-06-05T00:00:05Z", "leaf", "cancelled", parent="mid", root="root"),
                           *_root_flood(task_id="other")],
           results={"root": {"task_id": "root", "status": "completed"},
                    "mid": {"task_id": "mid", "status": "completed", "parent_task_id": "root", **meta},
                    "leaf": {"task_id": "leaf", "status": "cancelled", "parent_task_id": "mid", **meta}})
    messages = _run(tmp_path)
    report = next(m for m in messages if m.get("task_id") == "mid")
    assert (report["delegation_role"], report["parent_task_id"], report["task_terminal_status"]) == (
        "subagent", "root", "completed")
    assert [(m["parent_task_id"], m["subagent_event"]) for m in messages if m.get("task_id") == "leaf"] == [
        ("mid", "cancelled")], "the stopped child's only row stays with the card it nests in"
    assert not [m for m in messages if m.get("task_id") == "root"]


def test_receipt_lands_on_final_when_progress_rows_unread(tmp_path):
    """Executor attribution stays discoverable without "Load older": when the
    child's progress rows are outside the read tail, the persisted receipt lands
    on the one final row the window still holds."""
    _write(
        tmp_path,
        chat_lines=[_child_final("2026-06-05T00:00:10Z", "child")],
        progress_lines=_root_flood(),
        results={
            "root": {"task_id": "root", "status": "running"},
            "child": {
                "task_id": "child", "status": "completed",
                "subagent_envelope": {
                    "execution_evidence": {"delegated_runs_succeeded": 1},
                    "actual_substrate": "harness_used",
                },
            },
        },
    )
    final = next(m for m in _run(tmp_path) if m.get("task_id") == "child")
    assert final["parent_task_id"] == "root"
    assert final["execution_evidence"] == {"delegated_runs_succeeded": 1}
    assert final["actual_substrate"] == "harness_used"
    assert final["task_terminal_status"] == "completed"  # the answer also carries the stored ending (selected attempt)


def _receipt_result(**extra):
    return {"task_id": "child", "status": "completed", "subagent_envelope": {
        "execution_evidence": {"delegated_runs_succeeded": 1}, "actual_substrate": "harness_used"}, **extra}


@pytest.mark.parametrize("row_attempt, lands", [(2, True), (1, False)])
def test_the_receipt_belongs_to_the_selected_attempt(tmp_path, row_attempt, lands):
    """The stored result is attempt 2's. Another attempt's final keeps its lineage and words but takes
    neither that receipt nor that ending: an older ending never changes the meaning of the newer one."""
    final = json.loads(_child_final("2026-06-05T00:00:10Z", "child"))
    _write(
        tmp_path,
        chat_lines=[json.dumps({**final, "task_attempt": row_attempt})],
        progress_lines=_root_flood(),
        results={"root": {"task_id": "root", "status": "running"}, "child": _receipt_result(task_attempt=2)},
    )
    row = next(m for m in _run(tmp_path) if m.get("task_id") == "child")
    assert row["parent_task_id"] == "root" and row["text"] == "child answer"
    assert ("execution_evidence" in row) is lands and ("actual_substrate" in row) is lands
    assert ("task_terminal_status" in row) is lands


def _words(ts, text, attempt, kind=""):
    """One chat row of the child with its own words and attempt (`kind` "task_summary" makes it a summary)."""
    return json.dumps({**json.loads(_child_final(ts, "child", kind=kind)), "text": text, "task_attempt": attempt})


@pytest.mark.parametrize("tools", [False, True], ids=["no_tool_evidence", "evidence_carrier"])
def test_the_receipt_rides_the_current_final_not_the_words_before_it(tmp_path, tools):
    """One child, its progress rows outside the read tail, the stored result attempt 2's; three rows: an older
    attempt's answer, the same attempt's ordinary words, its current final. The executor's receipt (what ran, not how
    a message was delivered) belongs to the current final alone, with or without the host's tool-evidence carrier;
    every row keeps its lineage and words."""
    rows = (("2026-06-05T00:00:10Z", "older attempt answer", 1),
            ("2026-06-05T00:00:11Z", "ordinary words", 2),
            ("2026-06-05T00:00:12Z", "current final", 2))
    _write(
        tmp_path,
        chat_lines=[_words(*row) for row in rows],
        progress_lines=_root_flood(),
        results={"root": {"task_id": "root", "status": "running"}, "child": _receipt_result(task_attempt=2)},
    )
    if tools:  # a tool call of the child: the host adds an evidence carrier row, which takes the ending's status
        (tmp_path / "logs" / "tools.jsonl").write_text(json.dumps({
            "task_id": "child", "ts": "2026-06-05T00:00:05Z", "type": "tool_call", "tool": "read_file",
            "invocation_id": "child-call", "is_error": False}) + "\n", encoding="utf-8")
        ensure_current_store(tmp_path)
    shown = [m for m in _run(tmp_path) if m.get("task_id") == "child" and m.get("system_type") != "task_evidence"]
    assert [m["text"] for m in shown] == [text for _, text, _ in rows]
    assert all(m["parent_task_id"] == "root" for m in shown)
    assert [("execution_evidence" in m, "actual_substrate" in m) for m in shown] == [
        (False, False), (False, False), (True, True)]
    assert shown[-1]["execution_evidence"] == {"delegated_runs_succeeded": 1}
    assert shown[-1]["actual_substrate"] == "harness_used"
    if not tools:  # beside a carrier the host puts the ending's status on the carrier instead
        assert [m.get("task_terminal_status") for m in shown] == [None, None, "completed"]


def test_the_receipt_rides_the_selected_summary_not_the_plain_words_beside_it(tmp_path):
    """No progress row of the child in the window, a working root, its attempt 2 done; two rows: its ordinary mid-run
    words, then its durable summary. The summary is the one selected ending row, so it alone carries the executor's
    receipt and the stored ending; the fallback plain words of the same attempt carry neither."""
    _write(
        tmp_path,
        chat_lines=[_words("2026-06-05T00:00:10Z", "ordinary mid-run words", 2),
                    _words("2026-06-05T00:00:11Z", "durable final summary", 2, "task_summary")],
        progress_lines=_root_flood(),
        results={"root": {"task_id": "root", "status": "running"}, "child": _receipt_result(task_attempt=2)},
    )
    shown = [m for m in _run(tmp_path) if m.get("task_id") == "child"]
    assert [(m.get("system_type") or "", m["text"], m.get("actual_substrate"), m.get("task_terminal_status"))
            for m in shown] == [("", "ordinary mid-run words", None, None),
                                ("task_summary", "durable final summary", "harness_used", "completed")]
    assert "execution_evidence" not in shown[0] and shown[1]["execution_evidence"] == {"delegated_runs_succeeded": 1}


def test_an_older_attempts_summary_does_not_take_the_receipt_from_the_current_final(tmp_path):
    """The selected summary is the receipt's row only when it is the stored attempt's own: an attempt-1 summary beside
    the attempt-2 final carries nothing, and the final (the selected suitable plain words) keeps the receipt."""
    _write(
        tmp_path,
        chat_lines=[_words("2026-06-05T00:00:10Z", "older attempt summary", 1, "task_summary"),
                    _words("2026-06-05T00:00:11Z", "current final", 2)],
        progress_lines=_root_flood(),
        results={"root": {"task_id": "root", "status": "running"}, "child": _receipt_result(task_attempt=2)},
    )
    shown = [m for m in _run(tmp_path) if m.get("task_id") == "child"]
    assert [m["text"] for m in shown] == ["older attempt summary", "current final"]
    assert [("execution_evidence" in m, "actual_substrate" in m) for m in shown] == [(False, False), (True, True)]


def test_a_receipt_never_revives_an_unanchored_child(tmp_path):
    """The receipt follows the lineage anchor: a child whose parent is absent and dead is not decorated with it. Its
    settled final keeps its own identity (#4549): its result's ending decides that, never the receipt."""
    progress = [
        _lineage_row(f"2026-06-05T00:00:0{i}Z", "child", ev)
        for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))
    ]
    progress += _root_flood(task_id="other")
    _write(
        tmp_path,
        chat_lines=[_child_final("2026-06-05T00:00:10Z", "child")],
        progress_lines=progress,
        results={"root": {"task_id": "root", "status": "completed"}, "child": _receipt_result()},
    )
    final = next(m for m in _run(tmp_path) if m.get("task_id") == "child")
    assert (final["delegation_role"], final["parent_task_id"]) == ("subagent", "root")
    assert "execution_evidence" not in final and "actual_substrate" not in final


def test_project_thread_keeps_children_of_a_working_root(tmp_path):
    """A CLI tree homed into a Project room: the floor there is the root's OWN
    telemetry, so without the anchor every critic vanished on reopen. Main is
    untouched."""
    from ouroboros.projects_registry import create_project

    chat_id = int(create_project(tmp_path, "cli-tree")["chat_id"])
    _496_fixture(tmp_path, "running", chat_id=chat_id)

    project_rows = _run(tmp_path, {"chat_id": str(chat_id)})
    lineage = _child_rows(project_rows, progress=True)
    assert {m["task_id"] for m in lineage} == {"child1", "child2"}
    assert _child_rows(project_rows, progress=False)

    main_rows = _run(tmp_path, {"chat_id": "1"})
    assert _child_rows(main_rows, progress=True) == []
    assert _child_rows(main_rows, progress=False) == []


def test_a_media_delivery_row_does_not_represent_its_parent(tmp_path, healthy_main):
    """Carrying a task id is not the same as being that task's card.

    A photo, document or quiz is delivered mid-run and carries a real task id.
    Counting it as "the parent is represented" would let a parent with no
    closable fact in the window re-anchor a finished swarm — the zombie the
    recency floor existed to prevent, reintroduced through the new predicate.
    """
    chat = [
        json.dumps({
            "ts": "2026-06-05T02:30:00Z", "direction": "out", "chat_id": 1,
            "type": "photo", "text": "shot", "task_id": "root",
        }),
        _child_final("2026-06-05T00:00:10Z", "child1"),
    ]
    progress = [_lineage_row(f"2026-06-05T00:00:0{i}Z", "child1", ev)
                for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))]
    progress += _root_flood(task_id="other")
    _write(tmp_path, chat_lines=chat, progress_lines=progress)

    msgs = _run(tmp_path)
    assert not [m for m in msgs if m.get("task_id") == "child1" and m.get("is_progress")]
    final = next(m for m in msgs if m.get("text") == "child1 answer")
    # The child's own answer keeps the lineage it was written with (#4549), its ending unknown: never done.
    assert (final["delegation_role"], final["parent_task_id"], final["task_phase"]) == ("subagent", "root", "unfinished")


def test_a_grandchild_is_kept_with_the_swarm_it_belongs_to(tmp_path, healthy_main):
    """The predicate holds for the whole topology, not one level of it.

    A coordinator child finishes and is itself anchored to a represented root.
    Its own children must then be kept: dropping them reproduces #496 exactly
    one level further down, where nested delegation actually lives.
    """
    chat = [_child_final("2026-06-05T00:00:20Z", "leaf", parent="mid")]
    progress = []
    for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed")):
        progress.append(_lineage_row(f"2026-06-05T00:00:0{i}Z", "mid", ev, parent="root"))
    for i, ev in zip((4, 5, 6), ("scheduled", "running", "completed")):
        progress.append(_lineage_row(f"2026-06-05T00:00:0{i}Z", "leaf", ev, parent="mid", root="root"))
    progress += _root_flood()
    _write(tmp_path, chat_lines=chat, progress_lines=progress)

    msgs = _run(tmp_path)
    kept = {m.get("task_id") for m in msgs if m.get("is_progress")}
    assert "mid" in kept and "leaf" in kept
    final = next(m for m in msgs if m.get("text") == "leaf answer")
    assert final.get("delegation_role") == "subagent"


def test_a_folded_review_represents_the_task_it_is_shown_under(tmp_path, healthy_main):
    """A folded review group is stored under the review child, shown under the owner."""
    chat = [
        json.dumps({
            "ts": "2026-06-05T02:30:00Z", "direction": "system", "type": "skill_review",
            "chat_id": 1, "text": "review", "task_id": "review-child",
            "root_task_id": "root", "origin_task_id": "review-child",
            "origin_root_task_id": "root", "presentation_owner_task_id": "root",
            "group_id": "task:root:alpha", "skill": "alpha", "status": "clean",
            "job_status": "succeeded", "terminal_reason": "succeeded", "job_id": "job-1",
            "content_hash": "hash-1", "review_round": 1, "snapshot_attempt": 1,
            "snapshot_revised": False, "source": "tool",
        }),
        _child_final("2026-06-05T00:00:10Z", "child1"),
    ]
    progress = [_lineage_row(f"2026-06-05T00:00:0{i}Z", "child1", ev)
                for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))]
    progress += _root_flood(task_id="other")
    _write(tmp_path, chat_lines=chat, progress_lines=progress)

    msgs = _run(tmp_path)
    assert {m.get("task_id") for m in msgs if m.get("is_progress")} >= {"child1"}


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_a_finalizing_parent_counts_as_alive(tmp_path, status):
    """An answered root with open post-task synthesis is FINALIZING, not terminal.

    The file already treats that state as non-terminal for its own annotation;
    the anchor must agree, or a swarm vanishes in the seconds between the answer
    landing and synthesis settling.
    """
    chat = [_child_final("2026-06-05T00:00:10Z", "child1")]
    progress = [_lineage_row(f"2026-06-05T00:00:0{i}Z", "child1", ev)
                for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))]
    progress += _root_flood(task_id="other")
    _write(
        tmp_path, chat_lines=chat, progress_lines=progress,
        results={
            "root": {
                "status": status,
                "root_phase_checkpoint": {"post_task_synthesis": "running"},
            },
            "child1": {"status": "completed"},
        },
    )
    assert {m.get("task_id") for m in _run(tmp_path) if m.get("is_progress")} >= {"child1"}


def test_a_leaf_is_not_kept_by_a_root_when_its_own_parent_is_gone(tmp_path):
    """The chain must hold link by link, or the client mints a card nobody closes.

    A represented tree root is not evidence that a middle child belongs here.
    If the leaf's own parent left no row and is not alive, keeping the leaf makes
    the client synthesise that parent's card from the leaf's lineage — a card
    this response carries no fact to finish, which is the zombie the recency
    floor existed to prevent.
    """
    progress = [
        _lineage_row(f"2026-06-05T00:00:0{i}Z", "leaf", ev, parent="mid", root="root")
        for i, ev in zip((1, 2, 3), ("scheduled", "running", "completed"))
    ]
    progress += _root_flood(task_id="root")  # the ROOT is represented and flooding
    _write(tmp_path, chat_lines=[], progress_lines=progress, results={
        "root": {"status": "running"},
        "leaf": {"status": "completed"},
    })
    kept = {m.get("task_id") for m in _run(tmp_path) if m.get("is_progress")}
    assert "leaf" not in kept, "an absent, dead middle parent must not be revived"

    # Give the middle child one surviving lifecycle row and the chain holds again (the row is
    # stored like the supervisor stores it; the chain file was taken by the cutover at the first read).
    from ouroboros import dialogue_store as ds
    ds.append(tmp_path, "progress", json.loads(_lineage_row("2026-06-05T02:30:00Z", "mid", "completed", parent="root", root="root")))
    seed_result(tmp_path, "mid", {"_schema_version": 1, "task_id": "mid", "status": "completed"})
    kept = {m.get("task_id") for m in _run(tmp_path) if m.get("is_progress")}
    assert {"mid", "leaf"} <= kept
