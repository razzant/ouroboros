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


def _mk_ctx(tmp_path, sent, pushed, deliver=None):
    class Bridge:
        @staticmethod
        def push_log(data):
            # snapshot the dict AT PUSH TIME (later mutation would not count)
            pushed.append(json.loads(json.dumps(data)))

    class Ctx:
        DRIVE_ROOT = tmp_path
        RUNNING = {}
        WORKERS = {}
        PENDING = []
        bridge = Bridge()

        @staticmethod
        def persist_queue_snapshot(reason=""):
            pass

        @staticmethod
        def send_with_budget(chat_id, text, **kw):
            sent.append((chat_id, text, json.loads(json.dumps(kw.get("progress_meta") or {}))))
            if deliver is not None:
                deliver(chat_id, text, **kw)

        @staticmethod
        def load_state():
            return {}

        @staticmethod
        def save_state(st):
            pass

        @staticmethod
        def append_jsonl(path, data):
            from ouroboros.utils import append_jsonl
            append_jsonl(path, data)

        @staticmethod
        def sort_pending():
            pass

    return Ctx()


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


def _run(tmp_path, task_id, chat_id, delegation_role="subagent", *, deliver=None, running=None, stored=None):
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
        "_files_prepared_attempt": int(task.get("_attempt") or 1),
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
    cancel_intents.request_cancel(tmp_path, "queued-kid", source="http_single")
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
