"""The durable/transport split of the task_done delegation enrichment.

Adversarial-wave B-PY-1 pin: only call-site ordering protected the durable log
shape — this asserts it at the byte level so a refactor cannot silently start
persisting the transport-only keys.

Verifies Lane B claims at the byte level:
  1. events.jsonl task_done row does NOT carry the three delegation keys
     (durable format unchanged — enrichment is post-append, transport-only).
  2. bridge.push_log receives the SAME event WITH the keys (live log channel).
  3. send_with_budget fires exactly once for chat 0 with the truth meta.
  4. Negative (A2A) chat: no chat frame, log channel still enriched.
  5. Non-subagent task: push_log event carries NO delegation keys.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from tests._task_done_host import task_done_host as _mk_ctx  # the shared host; older importers keep this name


def _seed(tmp_path, task_id, chat_id, delegation_role="subagent", *, status="completed", **extra):
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    from ouroboros.task_results import write_task_result
    fields = dict(
        result="done",
        chat_id=chat_id,
        parent_task_id="root-9",
        root_task_id="root-9",
        delegation_role=delegation_role,
        executor_route="codex=gpt-5.6-sol",
        subagent_envelope={
            "execution_evidence": {
                "delegated_runs_started": 2,
                "delegated_runs_settled": 2,
                "delegated_runs_succeeded": 1,
                "delegated_runs_failed": 1,
            },
            "actual_substrate": "harness_used",
        },
    )
    write_task_result(tmp_path, task_id, status, **{**fields, **extra})


def _run(tmp_path, task_id, chat_id, delegation_role="subagent", *, deliver=None, running=None, stored=None, event=None):
    sent, pushed = [], []
    ctx = _mk_ctx(tmp_path, sent, pushed, deliver)
    task = {
        "id": task_id, "type": "task", "chat_id": chat_id,
        "delegation_role": delegation_role, "role": "researcher",
        "parent_task_id": "root-9", "root_task_id": "root-9",
        **(running or {}),
    }
    ctx.RUNNING[task_id] = {"task": task}
    _seed(tmp_path, task_id, chat_id, delegation_role, **(stored or {}))
    from ouroboros.headless import prepare_terminal_task_files
    from supervisor.events import _handle_task_done
    assert not prepare_terminal_task_files(tmp_path, task)["error"]
    evt = {
        "type": "task_done", "task_id": task_id, "task_type": "task",
        "worker_id": 0, "chat_id": chat_id,
        "ts": "2026-08-29T00:00:00Z",
        "_files_prepared_attempt": int(task.get("_attempt") or 1), **(event or {}),
    }
    _handle_task_done(evt, ctx)
    events_file = tmp_path / "logs" / "events.jsonl"
    rows = [json.loads(l) for l in events_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    done_rows = [r for r in rows if r.get("type") == "task_done" and r.get("task_id") == task_id]
    return sent, pushed, done_rows


KEYS = ("executor_route", "requested_executor_route", "execution_evidence", "actual_substrate")


def test_chat0_subagent_durable_vs_transport(tmp_path):
    sent, pushed, done_rows = _run(tmp_path, "child-a", 0)
    # 1. durable byte-level: no delegation keys in events.jsonl
    assert len(done_rows) == 1, done_rows
    for k in KEYS:
        assert k not in done_rows[0], f"durable task_done gained {k}: FORMAT CHANGE"
    # 2. live log channel enriched
    pushed_done = [p for p in pushed if p.get("type") == "task_done"]
    assert len(pushed_done) == 1
    assert pushed_done[0]["executor_route"] == "codex=gpt-5.6-sol"
    assert pushed_done[0]["execution_evidence"]["delegated_runs_failed"] == 1
    assert pushed_done[0]["actual_substrate"] == "harness_used"
    # 3. chat frame delivered exactly once, to chat 0
    assert [c for c, _t, _m in sent] == [0], sent
    meta = sent[0][2]
    assert meta["executor_route"] == "codex=gpt-5.6-sol"
    assert meta["execution_evidence"]["delegated_runs_succeeded"] == 1
    assert meta["actual_substrate"] == "harness_used"


def test_negative_a2a_subagent_no_chat_frame_but_log_enriched(tmp_path):
    sent, pushed, done_rows = _run(tmp_path, "child-b", -1002)
    assert sent == []
    pushed_done = [p for p in pushed if p.get("type") == "task_done"]
    assert len(pushed_done) == 1
    assert pushed_done[0]["executor_route"] == "codex=gpt-5.6-sol"
    for k in KEYS:
        assert k not in done_rows[0]


def test_terminal_first_chat_and_log_use_the_same_changed_coordinator_as_history(tmp_path, monkeypatch):
    from ouroboros.gateway.history import make_chat_history_endpoint
    from supervisor import message_bus

    live = []
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = live.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_: None)
    facts = {
        "parent_cognitive_route": {"model": "openai/at-start", "use_local_model": False, "chosen_by": "inherited"},
        "model": "openai/at-end", "coordinator_route": "openai/at-end", "use_local_model": False,
        "coordinator_billing": "measured", "coordinator_provenance": "parent_fallback",
    }
    _, pushed, [durable] = _run(tmp_path, "terminal-first", 1, deliver=message_bus.send_with_budget,
                                running={"model": "openai/at-start", "coordinator_route": "openai/at-start"},
                                stored=facts)
    [chat] = [frame for frame in live if frame.get("system_type") == "subagent_terminal_notice"]
    [log] = [frame for frame in pushed if frame["type"] == "task_done"]
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"limit": "20"})))
    [replay] = [row for row in json.loads(response.body)["messages"]
                if row.get("system_type") == "subagent_terminal_notice"]
    for frame in (chat, log, replay):
        assert {key: frame[key] for key in facts} == facts
    assert not facts.keys() & durable.keys(), "chat persists the metadata; log enrichment is transport-only"


def test_a_child_terminal_notice_names_the_physical_attempt_it_ends(tmp_path):
    """The companion notice carries the attempt the task_done names in ``execution_owner``, so a card that missed
    a retry dates the end by it and never closes with an earlier attempt's run report; another task's owner names none."""
    owner = {"task_id": "child-a2", "task_attempt": 2}
    sent, pushed, _ = _run(tmp_path, "child-a2", 1, running={"_attempt": 2, "_execution_owner": owner},
                           stored={"execution_owner": owner})
    [log] = [frame for frame in pushed if frame["type"] == "task_done"]
    [notice] = [meta for _c, _t, meta in sent if meta.get("subagent_event")]
    assert log["execution_owner"]["task_attempt"] == notice["task_attempt"] == 2
    sent, _, _ = _run(tmp_path, "child-other", 1, stored={"execution_owner": {"task_id": "someone-else", "task_attempt": 3}})
    [notice] = [meta for _c, _t, meta in sent if meta.get("subagent_event")]
    assert "task_attempt" not in notice


def _ending_host(tmp_path, monkeypatch):
    """The real sender and task-done handler over one disposable root, and the chat frames a page gets from them."""
    from supervisor import message_bus
    from tests._cancel_intents_shared import local_answer_host

    (tmp_path / "logs").mkdir()
    sender, frames = local_answer_host(tmp_path, monkeypatch)
    monkeypatch.setattr(message_bus, "_BRIDGE", message_bus.get_bridge())
    ctx = _mk_ctx(tmp_path, [], [])
    ctx.send_with_budget = sender.send_with_budget
    return ctx, frames


def _end_child(ctx, tid, words, *, attempt=1, end_first=False):
    """A running child's real ending: its worker stores the result and makes its final and ``task_done``, which the host
    handles in that order, or in the other one when the end was rebuilt from the stored result and names no answer."""
    from ouroboros.agent_task_pipeline import emit_task_results
    from ouroboros.headless import prepare_terminal_task_files
    from supervisor.events import _handle_task_done
    from supervisor.events_chat_delivery import _handle_send_message
    from tests._store_shared import seed_result

    root, pending = ctx.DRIVE_ROOT, []
    task = {"id": tid, "type": "task", "chat_id": 1, "text": "Check.", "role": "researcher", "delegation_role": "subagent",
            "parent_task_id": "root-9", "root_task_id": "root-9", **({"_attempt": attempt} if attempt else {}),
            "_execution_owner": {"task_id": tid, "task_attempt": attempt}}
    ctx.RUNNING[tid] = {"task": task}
    seed_result(root, tid, {**{key: task[key] for key in ("chat_id", "role", "delegation_role", "parent_task_id", "root_task_id")},
                            "status": "running", "task_attempt": attempt, "execution_owner": task["_execution_owner"]})
    emit_task_results(SimpleNamespace(drive_root=root, repo_dir=root), None, None, pending, task, words,
                      {"rounds": 1, "terminal_origin": "model_final"}, {"tool_calls": [], "reasoning_notes": []}, 0.0,
                      root / "logs")
    assert not prepare_terminal_task_files(root, task)["error"]
    [final] = [row for row in pending if row["type"] == "send_message"]
    [done] = [row for row in pending if row["type"] == "task_done"]
    done = {**done, "worker_id": 0, "_files_prepared_attempt": attempt or 1}
    assert done["_child_answer_id"] == final["delivery_id"]
    if end_first:
        del done["_child_answer_id"]
    steps = [(_handle_send_message, final), (_handle_task_done, done)]
    for handle, event in reversed(steps) if end_first else steps:
        handle(event, ctx)
    return final["delivery_id"]


def _history(tmp_path):
    from ouroboros.gateway.history import make_chat_history_endpoint

    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    assert response.status_code == 200
    return json.loads(response.body)["messages"]


def _reports(rows, tid):
    """The rows a client may take for the child's own report, by the three facts its ending's notice points at."""
    return [(row["delivery_id"], row["task_attempt"], row.get("text") or row.get("content")) for row in rows
            if row.get("task_id") == tid and row.get("role") == "assistant" and row.get("terminal_origin") == "model_final"]


def _notices(rows, tid):
    return [row for row in rows if row.get("task_id") == tid and row.get("system_type") == "subagent_terminal_notice"]


def _detail(tmp_path, tid):
    """The real ``GET /api/tasks/{task_id}``: where a page that missed this ending's frames reads it."""
    from tests._task_file_http import task_file_client

    response = task_file_client(tmp_path).get(f"/api/tasks/{tid}")
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize(("attempt", "end_first"), [(0, False), (2, True)], ids=["report-first", "end-first"])
def test_a_childs_ending_names_the_report_it_repeats_live_and_on_a_cold_read(tmp_path, monkeypatch, attempt, end_first):
    """One ending makes two rows of the same words (#1698): the child's own report and the host's notice, which previews
    it. The notice names that report by its id and attempt, so a client can show the words once; both rows stay whole.
    So does the detail a page reads when it missed both frames, beside the whole result.
    Two children who wrote the same words, and one who had said them while working, stay three utterances."""
    from supervisor import message_bus

    ctx, frames = _ending_host(tmp_path, monkeypatch)
    words = "Payment works on the phone. " * 200  # longer than the preview: its text alone could not name the report
    message_bus.send_with_budget(1, words, is_progress=True, task_id="twin-a", narration=True, progress_meta={
        "delegation_role": "subagent", "parent_task_id": "root-9", "root_task_id": "root-9"})
    ids = {tid: _end_child(ctx, tid, words, attempt=attempt, end_first=end_first) for tid in ("twin-a", "twin-b")}
    assert len(set(ids.values())) == 2
    for rows in (frames, _history(tmp_path)):
        for tid, delivery_id in ids.items():
            assert _reports(rows, tid) == [(delivery_id, attempt, words)]
            [notice] = _notices(rows, tid)
            assert (notice["copied_final_delivery_id"], notice["task_attempt"]) == (delivery_id, attempt)
            assert notice["result_truncated"] is True and notice["result"].startswith("Payment works on the phone.")
            assert "delivery_id" not in notice, "the copy is not a second report"
        assert len([row for row in rows if (row.get("text") or row.get("content")) == words]) == 3
    for tid, delivery_id in ids.items():
        detail = _detail(tmp_path, tid)
        assert (detail["copied_final_delivery_id"], detail["task_attempt"], detail["result"]) == (delivery_id, attempt, words)


def test_a_childs_revised_report_is_no_longer_proven_its_own_final(tmp_path, monkeypatch):
    """On a child's delivered report ``terminal_origin`` says whose words the row holds, so its ending's notice can leave
    them to that row (#1698). An edit drops it and keeps the delivery id and attempt; the old words, edited back or
    replayed, do not bring it back. On any other row the key is its attempt's ending, which an edit does not touch."""
    from ouroboros import dialogue_store
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_projection import _project_row

    ctx, _frames = _ending_host(tmp_path, monkeypatch)
    words, edited = "Two rows match the sample.", "One row matches the sample."
    final = _end_child(ctx, "kid", words)
    [(seq, sent)] = [(entry.seq, entry.row) for entry in dialogue_store.iter_rows(tmp_path, "chat")
                     if entry.row.get("text") == words]

    def revise(text):
        return dialogue_store.revise_text(tmp_path, "chat", seq, text)

    def served(text):  # the facts by which a client pairs a row with the notice's copy
        return [(row["task_attempt"], row.get("delivery_id"), row.get("terminal_origin")) for row in _history(tmp_path)
                if (row.get("text") or row.get("content")) == text]

    assert revise(words) == sent and served(words) == [(1, final, "model_final")]  # the same words: still proven
    unproven = {key: value for key, value in sent.items() if key not in ("reply_attempt", "terminal_origin")}
    assert (unproven["delivery_id"], unproven["task_attempt"]) == (final, 1)
    assert revise(edited) == {**unproven, "text": edited} and served(edited) == [(1, None, None)]
    assert revise(words) == unproven
    replay = dialogue_store.append(tmp_path, "chat", sent, idempotent=True)
    assert (replay.duplicate, replay.seq, replay.row) == (True, seq, unproven)
    assert served(words) == [(1, None, None)]
    [notice] = _notices(_history(tmp_path), "kid")
    assert (notice["copied_final_delivery_id"], notice["result"]) == (final, words)  # its own copy stays for the reader

    summary = _project_row("kid", load_task_result(tmp_path, "kid"), {}, {"chat_id": 1})  # the child's terminal card
    assert summary["delegation_role"] == "subagent" and "delivery_id" not in summary
    for other in (summary, {**sent, "task_id": "root-9", "delegation_role": "root"}):
        stored = dialogue_store.append(tmp_path, "chat", other)
        assert dialogue_store.revise_text(tmp_path, "chat", stored.seq, edited)["terminal_origin"] == "model_final"


def test_a_second_attempts_ending_does_not_name_the_first_ones_report_as_its_own(tmp_path, monkeypatch):
    """The same words from two attempts share a delivery id, so only the first attempt's row is in the chat. The second
    ending names its own attempt, for which no row stands: a client keeps that notice's copy, and its detail's."""
    ctx, frames = _ending_host(tmp_path, monkeypatch)
    first, second = (_end_child(ctx, "kid", "Checked twice.", attempt=attempt) for attempt in (1, 2))
    assert first == second
    for rows in (frames, _history(tmp_path)):
        assert _reports(rows, "kid") == [(first, 1, "Checked twice.")]
        assert [(row["copied_final_delivery_id"], row["task_attempt"]) for row in _notices(rows, "kid")] == [(first, 1), (first, 2)]
    detail = _detail(tmp_path, "kid")
    assert (detail["copied_final_delivery_id"], detail["task_attempt"], detail["result"]) == (first, 2, "Checked twice.")


def test_a_childs_ending_names_only_a_report_its_stored_result_proves(tmp_path):
    """Its own origin, attempt and whole text prove it; equal words alone never do. Linked or not, the notice keeps its
    copy and says which of its previews are cut."""
    from supervisor.terminal_delivery import delivery_id_for

    own, error = "own", "The model stopped answering. "
    for name, (stored, answer, linked) in {
        "named": ({}, own, True),
        "unnamed": ({}, "", True),  # the end was rebuilt from the stored result
        "failed": ({"status": "failed", "error": error.ljust(1000, ".")}, own, True),  # its partial report is its own too
        "failed-long": ({"status": "failed", "error": error.ljust(1001, ".")}, own, True),
        "at-the-limit": ({"result": "x" * 4000}, "", True),
        "other-words": ({}, "final:someone:0000000000000000", False),  # this end sent another text
        "host-notice": ({"terminal_origin": "host_notice"}, own, False),
        "host-salvage": ({"terminal_origin": "host_salvage"}, own, False),
        "no-origin": ({"terminal_origin": ""}, own, False),  # stored before origins
        "no-attempt": ({"execution_owner": {}}, own, False),
        "empty-owner": ({"execution_owner": {}, "task_attempt": 2}, own, True),  # says nothing against the recorded attempt
        "foreign-owner": ({"execution_owner": {"task_id": "someone-else", "task_attempt": 2}}, own, False),
        # The attempt recorded beside such an owner does not make up for it: the equal number is another task's, or no one's.
        "foreign-owner-beside-attempt": ({"execution_owner": {"task_id": "someone-else", "task_attempt": 2}, "task_attempt": 2},
                                         own, False),
        "unread-owner-beside-attempt": ({"execution_owner": {"kind": "pooled"}, "task_attempt": 2}, own, False),
        "other-attempt": ({"task_attempt": 1}, own, False),  # the stored words are another attempt's
        "empty": ({"result": ""}, "", False),
    }.items():
        owner = {"task_id": name, "task_attempt": 2}
        stored = {"result": "Checked.", "terminal_origin": "model_final", "execution_owner": owner, **stored}
        delivery_id = delivery_id_for(name, stored["result"])
        event = {"execution_owner": stored["execution_owner"] or owner,  # as ``emit_task_results`` names it
                 **({"_child_answer_id": delivery_id if answer == own else answer} if answer else {})}
        sent, _, [durable] = _run(tmp_path, name, 1, running={"_attempt": 2, "_execution_owner": owner}, stored=stored,
                                  event=event)
        [notice] = [meta for _c, _t, meta in sent if meta.get("subagent_event")]
        assert notice.get("task_attempt") == (2 if event["execution_owner"] == owner else None), name
        assert notice.get("copied_final_delivery_id") == (delivery_id if linked else None), name
        assert notice["result"] == stored["result"] and notice["result_truncated"] is False, name
        cut = name == "failed-long"
        assert notice["error_truncated"] is cut and (notice["error"] != stored.get("error", "")) is cut, name
        assert "copied_final_delivery_id" not in durable, name
        # Its detail reads the same proof. Which send the end named is not stored: that id then finds no row to pair with.
        detail, named = _detail(tmp_path, name), linked or name == "other-words"
        assert detail.get("copied_final_delivery_id") == (delivery_id if named else None), name
        assert detail["result"] == stored["result"] and (not named or detail["task_attempt"] == 2), name


def test_only_an_ended_childs_detail_names_the_final_its_result_repeats(tmp_path):
    """A root's answer has no host copy to pair with, a running child has ended nothing, and an ending whose execution
    another task claims proves no attempt. A copy id their records carry is not served; the ended child's is derived."""
    from ouroboros.task_results import load_task_result
    from supervisor.terminal_delivery import delivery_id_for
    from tests._store_shared import seed_result

    for tid, own in {"kid": {}, "root": {"delegation_role": "root", "parent_task_id": ""}, "busy": {"status": "running"},
                     "claimed": {"execution_owner": {"task_id": "someone-else", "task_attempt": 0}}}.items():
        stale = f"final:{tid}:0000000000000000"
        seed_result(tmp_path, tid, {"status": "completed", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "root-9",
                                    "result": "Checked.", "terminal_origin": "model_final", "task_attempt": 0,
                                    "copied_final_delivery_id": stale, **own})
        assert load_task_result(tmp_path, tid)["copied_final_delivery_id"] == stale, tid
        named = delivery_id_for(tid, "Checked.") if tid == "kid" else None
        assert _detail(tmp_path, tid).get("copied_final_delivery_id") == named, tid


@pytest.mark.parametrize(("cause", "result", "incident"), [
    ("server_timeout", "", "The provider reported a server timeout."),
    ("content_filter", "Partial findings", "The provider's content filter stopped this request."),
    ("", "", ""),
])
def test_failed_child_projects_its_usable_incident_live_and_on_reopen(tmp_path, monkeypatch, cause, result, incident):
    from ouroboros.gateway.history import make_chat_history_endpoint
    from supervisor import message_bus

    live = []
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = live.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_: None)
    diagnostic = "Synthetic provider diagnostic, not a public cause."
    provider_notice = f"⚠️ {incident}\n{diagnostic}" if cause == "server_timeout" else diagnostic
    _, pushed, _ = _run(tmp_path, "failed-child", 1, deliver=message_bus.send_with_budget, stored={
        "status": "failed", "result": result, "reason_code": "provider_unavailable",
        "terminal_provider_cause": cause, "terminal_provider_notice": provider_notice,
    })
    [live_notice] = [row for row in live if row.get("system_type") == "subagent_terminal_notice"]
    [live_done] = [row for row in pushed if row.get("type") == "task_done"]
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"limit": "20"})))
    rows = json.loads(response.body)["messages"]
    [history_notice] = [row for row in rows if row.get("system_type") == "subagent_terminal_notice"]
    for row in (live_done, live_notice, history_notice):
        assert (row.get("completion_notice", {}).get("provider_incident") or "") == incident
        assert diagnostic not in json.dumps(row)
    for row in (live_notice, history_notice):
        assert row["subagent_event"] == "failed" and row["result"] == result


@pytest.mark.parametrize("later_attempt", [None, 2], ids=["missing-result", "later-success"])
def test_replay_keeps_the_terminal_notice_own_incident(tmp_path, later_attempt):
    from ouroboros.dialogue_store import append
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.task_reads import TaskReads

    child = "failed-child"
    incident = "The provider reported a server timeout."
    append(tmp_path, "progress", {
        "type": "send_message", "direction": "out", "role": "system", "is_progress": True,
        "chat_id": 1, "ts": "2026-11-20T09:00:00Z", "content": "Subagent failed.",
        "task_id": child, "task_attempt": 1, "subagent_event": "failed", "subagent_task_id": child,
        "parent_task_id": "root-9", "root_task_id": "root-9", "delegation_role": "subagent",
        "system_type": "subagent_terminal_notice", "status": "failed",
        "completion_notice": {"provider_incident": incident, "detail": "Private test detail."},
    })
    if later_attempt is None:
        assert TaskReads(tmp_path).absent(child)
    else:
        _seed(tmp_path, child, 1, task_attempt=later_attempt)
        assert TaskReads(tmp_path).effective(child)["task_attempt"] == later_attempt

    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"limit": "20"})))
    [notice] = [row for row in json.loads(response.body)["messages"]
                if row.get("system_type") == "subagent_terminal_notice"]
    assert notice["task_attempt"] == 1
    assert notice["completion_notice"] == {"provider_incident": incident}
    if later_attempt is not None:
        assert notice["current_outcome"]["status"] == "completed"


@pytest.mark.parametrize(("kind", "saved_notice"), [
    ("subagent_terminal_notice", {"provider_incident": {"detail": "Private test detail."}}),
    ("subagent_terminal_notice", {"provider_incident": "  "}),
    ("subagent_terminal_notice", "The provider reported a server timeout."),
    ("", {"provider_incident": "The provider reported a server timeout."}),
], ids=["structured-incident", "blank-incident", "non-object-notice", "ordinary-progress"])
def test_progress_replay_does_not_invent_or_import_an_incident(tmp_path, kind, saved_notice):
    from ouroboros.gateway.history import _collect_progress_rows

    rows, _ = _collect_progress_rows(tmp_path / "logs" / "progress.jsonl", tmp_path, 20, lambda *_: True,
                                     selected_entries=[{"content": "Progress.", "system_type": kind,
                                                        "completion_notice": saved_notice}])
    [row] = rows
    assert "completion_notice" not in row


def test_a_child_refused_at_dispatch_names_the_session_route_its_row_named(tmp_path):
    """Live, its card said ``{harness} · blocked`` from the dispatch caps; the record keeps no route (nothing ran
    on it), so the terminal carriers take it from the configured row. An API-model row names none, as live."""
    from ouroboros.task_results import write_task_result
    from supervisor.subagent_task_truth import terminal_executor_route

    def refused(kind, target):
        return dict(result="⚠️ SUBAGENT_UNAVAILABLE: this subagent could not start.", chat_id=0,
                    parent_task_id="root-9", root_task_id="root-9", delegation_role="subagent",
                    effective_executor="blocked", executor_route="", reason_code="subagent_executor_unavailable",
                    configured_subagent={"route": {"kind": kind, "target_id": target, "credential_profile_id": "acct"}})

    session, api = refused("agent_session", "claude=claude-opus-5-5:high"), refused("api_model", "openai/gpt-6")
    assert (terminal_executor_route(session), terminal_executor_route(api)) == ("claude", "")
    # A recorded route stays the record's, and a child that ran natively names none.
    assert terminal_executor_route({**session, "executor_route": "codex=gpt-6-astra"}) == "codex=gpt-6-astra"
    assert terminal_executor_route({**session, "effective_executor": "native"}) == ""
    for task_id, fields, route in (("child-r", session, "claude"), ("child-q", api, None)):
        (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
        sent, pushed = [], []
        ctx = _mk_ctx(tmp_path, sent, pushed)
        task = {"id": task_id, "type": "task", "chat_id": 0, "delegation_role": "subagent", "role": "critic",
                "parent_task_id": "root-9", "root_task_id": "root-9"}
        ctx.RUNNING[task_id] = {"task": task}
        write_task_result(tmp_path, task_id, "failed", **fields)
        from ouroboros.headless import prepare_terminal_task_files
        from supervisor.events import _handle_task_done
        assert not prepare_terminal_task_files(tmp_path, task)["error"]
        _handle_task_done({"type": "task_done", "task_id": task_id, "task_type": "task", "worker_id": 0, "chat_id": 0,
                           "ts": "2026-11-06T00:00:00Z", "_files_prepared_attempt": 1}, ctx)
        pushed_done = [p for p in pushed if p.get("type") == "task_done"]
        assert pushed_done[0].get("executor_route") == route, task_id
        assert [meta["executor_route"] for _c, _t, meta in sent] == [route or ""], task_id
        # Both carriers also name what the row selected, its model included and its account pin never.
        selected = {"kind": fields["configured_subagent"]["route"]["kind"],
                    "target_id": fields["configured_subagent"]["route"]["target_id"]}
        assert pushed_done[0]["requested_executor_route"] == selected, task_id
        assert [meta["requested_executor_route"] for _c, _t, meta in sent] == [selected], task_id


@pytest.mark.parametrize("stored_lineage", ["top_level", "legacy_metadata", "explicit_root"])
def test_a_child_cancelled_while_queued_frames_its_selection_without_a_running_row(tmp_path, monkeypatch, stored_lineage):
    """The real pending cancellation (cancel_task_by_id -> _finish_captured_pending -> _emit_cancel_task_done) removes
    the child from PENDING and never puts it in RUNNING, so ``task`` is {} at the terminal dispatch: its already loaded
    stored result names the child, and the pushed frame carries the selection (never the pin, never a route it did
    not get), while the durable row and the chat-notice gating stay as they were. A result that keeps its lineage only
    in legacy ``metadata`` is a child here as in its detail; an explicit top-level root role outranks that copy."""
    from ouroboros import cancel_intents
    from ouroboros.task_results import write_task_result
    from supervisor import queue, task_lifecycle, workers
    from supervisor.events import _handle_task_done

    emitted = []
    for name, value in (("DRIVE_ROOT", tmp_path), ("PENDING", []), ("RUNNING", {}), ("ADMISSION_RESERVATIONS", {})):
        monkeypatch.setattr(queue, name, value)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)
    monkeypatch.setattr(workers, "WORKERS", {}, raising=False)
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: SimpleNamespace(put=emitted.append))
    monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {}, raising=False)
    monkeypatch.setattr(task_lifecycle, "_ACTIVE_CASCADE_FENCES", {}, raising=False)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    snapshot = {"schema": 1, "selected_subagent_id": "row", "config_fingerprint": "fp",
                "route": {"kind": "agent_session", "target_id": "codex=gpt-5.5-mini", "credential_profile_id": "acct"}}
    lineage = dict(parent_task_id="root-9", root_task_id="root-9", delegation_role="subagent", role="checker")
    task = {"id": "queued-kid", "type": "task", "chat_id": 0, **lineage, "configured_subagent": snapshot}
    stored = {"top_level": lineage, "legacy_metadata": {"metadata": lineage},
              "explicit_root": {"delegation_role": "root", "metadata": lineage}}[stored_lineage]
    write_task_result(tmp_path, "queued-kid", "scheduled", chat_id=0, configured_subagent=snapshot, **stored)
    queue.PENDING.append(task)
    cancel_intents.request_cancel(tmp_path, "queued-kid", source="http_cascade", scope=cancel_intents.SCOPE_CASCADE)
    assert task_lifecycle.cancel_task_by_id("queued-kid")
    [done_event] = [evt for evt in emitted if evt.get("type") == "task_done"]
    assert "_files_prepared_attempt" not in done_event and queue.RUNNING == {}
    sent, pushed = [], []
    ctx = _mk_ctx(tmp_path, sent, pushed)
    assert ctx.RUNNING == {}
    _handle_task_done(done_event, ctx)
    [frame] = [p for p in pushed if p.get("type") == "task_done"]
    assert frame["status"] == "cancelled"
    if stored_lineage == "explicit_root":
        assert "requested_executor_route" not in frame, "a root names no helper selection"
        return
    assert frame["requested_executor_route"] == {"kind": "agent_session", "target_id": "codex=gpt-5.5-mini"}
    assert "executor_route" not in frame and "acct" not in json.dumps(frame), "never dispatched; no pin travels"
    rows = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    [durable] = [row for row in rows if row.get("type") == "task_done" and row.get("task_id") == "queued-kid"]
    assert not set(KEYS) & durable.keys(), "the enrichment is transport-only"
    assert sent == [], "no RUNNING row: the chat notice gating is unchanged"


def test_non_subagent_log_channel_not_enriched(tmp_path):
    sent, pushed, done_rows = _run(tmp_path, "root-task", 1, delegation_role="")
    pushed_done = [p for p in pushed if p.get("type") == "task_done"]
    assert len(pushed_done) == 1
    for k in KEYS:
        assert k not in pushed_done[0], f"non-subagent push_log gained {k}"
        assert k not in done_rows[0]


@pytest.mark.parametrize('queue_attempt', [None, 1])
@pytest.mark.parametrize('done_first', [False, True])
def test_direct_physical_zero_reaches_live_metrics_and_cold_history(tmp_path, monkeypatch, queue_attempt, done_first):
    import asyncio
    from types import SimpleNamespace

    from ouroboros import agent_task_pipeline as pipeline
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.task_status import execution_owner_record
    from supervisor.events_worker_reports import _handle_task_metrics
    from supervisor.events import _handle_task_done
    from tests._dialogue import chat_rows
    from tests._store_shared import delete_result

    tid = 'direct-zero'
    logs = tmp_path / 'logs'
    logs.mkdir()
    task = {'id': tid, 'type': 'task', 'chat_id': 1, 'text': 'Check', '_is_direct_chat': True,
            '_skip_post_task_synthesis': True}
    owner = execution_owner_record(tmp_path, task, 'direct')
    task['_execution_owner'] = owner
    if queue_attempt is not None:
        task['_attempt'] = queue_attempt
    pipeline.write_task_result(tmp_path, tid, 'running', task_attempt=0, execution_owner=owner, chat_id=1)
    pushed, pending = [], []
    ctx = _mk_ctx(tmp_path, [], pushed)
    ctx.RUNNING[tid] = {'task': task, 'attempt': 1}
    monkeypatch.setattr(pipeline, '_task_cost_fields', lambda *_: {'total_rounds': 99})
    pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None,
                               pending, task, 'Checked.', {'rounds': 3},
                               {'tool_calls': [], 'reasoning_notes': []}, 0.0, logs)
    handlers = {'task_done': _handle_task_done, 'task_metrics': _handle_task_metrics}
    sequence = ['task_done', 'task_metrics'] if done_first else ['task_metrics', 'task_done']
    for kind in sequence:
        handlers[kind](json.loads(json.dumps(next(e for e in pending if e['type'] == kind))), ctx)
    live = [row for row in pushed if row.get('type') in {'task_done', 'task_metrics_event'}]
    assert [row['type'] for row in live] == [kind if kind == 'task_done' else 'task_metrics_event' for kind in sequence]
    [done] = [row for row in live if row['type'] == 'task_done']
    [metrics] = [row for row in live if row['type'] == 'task_metrics_event']
    assert done['execution_owner']['task_id'] == tid and done['execution_owner']['task_attempt'] == 0
    assert metrics['task_attempt'] == 0 and metrics['rounds'] == 3
    [evaluation] = [row for line in (logs / 'events.jsonl').read_text().splitlines()
                    if (row := json.loads(line)).get('type') == 'task_eval']
    [facts] = [row for row in chat_rows(tmp_path) if row.get('summary_kind') == 'host_task_facts']
    assert evaluation['task_attempt'] == facts['task_attempt'] == 0 and facts['rounds'] == 3
    delete_result(tmp_path, tid)
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={'chat_id': '1'})))
    assert response.status_code == 200
    assert any(row.get('task_id') == tid and row.get('system_type') == 'task_summary'
               and row.get('task_attempt') == 0 and row.get('rounds') == 3
               for row in json.loads(response.body)['messages'])
