"""An old round's one Resume send on the person's own strict chat template (#4774).

Old builds did not save this unresolved-round marker for provider ``local`` or a loopback peer; a LAN peer was
eligible. Here the lost answer is from a remote gateway, and Settings now selects a strict LAN server. The real
queue grants Resume, the worker restores the JSON checkpoint and consumes the grant before the resumed round sends.
"""
from __future__ import annotations

import copy
import json
import queue

import httpx
import pytest

from ouroboros import local_role_order, send_clock as sc, usage_accounting as ua
from ouroboros.llm import LLMClient
from tests._budget_pause_exact_helpers import _install_queue, _quiet_external, _running_row
from tests._ollama import LlamaCppHTTP, OllamaHTTP, TOOLS, _chat_completion, completed
from tests._ollama import install_http as install_http  # noqa: F401 - fixture
from tests._openai_sse import streamed_reply
from tests._shared import saved_settings
from tests._socket_seal import block_network_except_socketpair
from tests._usage_store_testing import attempt_rows_in_start_order

WORK, ROUND_IDX = "t-strict", 4
LEGACY = {"round_id": f"old-exec:round:{ROUND_IDX}", "count": 1, "backoff_sec": 4.0,
          "error_kind": "provider_outcome_unknown"}  # the record as those builds wrote it
GATEWAY, GATEWAY_MODEL = "https://compat.invalid/v1", "openai-compatible::gateway-model"  # where the answer was lost
OWN_HOST, OWN_MODEL = "192.168.1.20", "openai-compatible::mock-model"
OWN = {"/v1": f"http://{OWN_HOST}:8080/v1", "native Ollama": f"http://{OWN_HOST}:11434/v1"}
POLICY = sc.SendClockPolicy("Europe/Moscow")


def _servers(lane, chats, at_post):
    """The gateway answers nothing; the person's server refuses before generation a request whose turns do not
    alternate (llama.cpp's 400, Ollama's 500 on a GGUF template) and answers any other. ``chats``: each chat
    request's host and whether its turns alternate."""
    def taken(request, rows):
        turns = [row["role"] for row in rows if row["role"] in ("user", "assistant") and not row.get("tool_calls")]
        chats.append((request.url.host, all(role == ("user", "assistant")[i % 2] for i, role in enumerate(turns))))
        at_post()
        return chats[-1] == (OWN_HOST, True)

    def ollama(body):
        return completed(message={"role": "assistant", "content": "ok"}) if chats[-1][1] else httpx.Response(
            500, json={"error": "conversation roles must alternate user/assistant/user/assistant/..."})

    own = LlamaCppHTTP() if lane == "/v1" else OllamaHTTP(reply=ollama, template_source="gguf_chat_template")

    def handle(request):
        chat = request.method == "POST" and request.url.path.endswith(("/chat/completions", "/api/chat"))
        if request.url.host != OWN_HOST:
            if chat:
                chats.append((request.url.host, None))
            return httpx.Response(404, json={"detail": "Not Found"})
        if chat and lane == "/v1":
            body = json.loads(request.content)
            if not taken(request, body["messages"]):
                return httpx.Response(400, json={"error": {"code": 400, "type": "invalid_request_error",
                                      "message": "Conversation roles must alternate user/assistant/user/assistant/..."}})
            return streamed_reply() if body.get("stream") else _chat_completion("from llama.cpp")
        if chat:
            taken(request, json.loads(request.content)["messages"])
        return own(request)

    return handle


@pytest.mark.parametrize("old_round", [False, True], ids=["ordinary restored round", "old round's Resume"])
@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_a_restored_round_reaches_a_strict_route_moved_to_by_a_settings_save(
        tmp_path, monkeypatch, install_http, lane, old_round):
    """The old round's one send goes as the alternating copy and is answered: one POST, the old record and its
    claim end, the route learns nothing. An ordinary restored round keeps its repair: refused, then taken."""
    import ouroboros.request_wire_contract as wire
    from ouroboros import budget_pause, config, context_fit as cf, loop_llm_call, owner_wait, working_checkpoint
    from ouroboros.loop_round_limits import _RoundLimitContext
    from ouroboros.loop_routes import bind_round_route
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.transport_custody import legacy_resume_held, prepare_legacy_round

    def no_socket(*_a, **_kw):
        pytest.fail("every peer is the in-process double")

    block_network_except_socketpair(monkeypatch, no_socket)
    monkeypatch.setattr(local_role_order, "_records", {})
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path / "wire")
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _ctx: "unwritten checkpoint")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "capability-evidence")
    root = tmp_path / "run"
    (root / "logs").mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    saved_settings(monkeypatch, root, OUROBOROS_MODEL=GATEWAY_MODEL, OPENAI_COMPATIBLE_BASE_URL=GATEWAY,
                   OPENAI_COMPATIBLE_API_KEY="fixture-key", OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": 60_000},
                   OUROBOROS_CONTEXT_MODE="max", OUROBOROS_MODEL_FALLBACKS="", USE_LOCAL_MODEL="false",
                   USE_LOCAL_MAIN="false")
    queue_control, queue_state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr(queue_state, "budget_remaining", lambda *_a, **_kw: 5.0)
    _quiet_external(monkeypatch, budget_pause)
    _running_row(root, WORK)
    chats, persisted = [], []

    def at_post():
        assert budget_pause.budget_pause_row(root, WORK)["grant"]["consumed_at"]
        if old_round:
            _, checkpoint = working_checkpoint.read_working(root, WORK, 1)
            persisted.append(checkpoint["usage"])

    install_http(_servers(lane, chats, at_post))
    task = {"model": GATEWAY_MODEL, "use_local_model": False, "model_role": "main"}
    core = cf.ContextCore("SYSTEM", "BIBLE", "", "", "Identity", "Facts", '"Finish"')

    def plan(resolver=cf.resolve_context_fit_route):
        return cf.build_context_fit_plan(None, core, task, preferred_mode="max", tool_schemas=[],
                                         reasoning_effort="high", route_resolver=resolver)

    old = ToolRegistry(repo_dir=tmp_path, drive_root=root)._ctx  # the old process: Main on the gateway
    old.task_id, old.task_metadata, old.task_attempt, old.budget_drive_root = WORK, {}, 1, root
    old.active_model, old.active_use_local, old.active_effort = GATEWAY_MODEL, False, "high"
    old.active_context_mode, old.context_fit_plan = "max", plan()
    old.primary_route = {"model": GATEWAY_MODEL, "use_local": False, "role": "main"}
    saved = {"execution_id": "old-exec"}
    if old_round:
        saved.update(_last_llm_error_kind="provider_outcome_unknown", _last_llm_retry_same_request=True,
                     _transport_deaths=dict(LEGACY))
    state = owner_wait.continuation_state(old, old.context_fit_plan.messages_for("max"), {}, saved, ROUND_IDX, [], set())
    state["pause_id"] = "saved-pause"
    source = owner_wait.store_continuation_source(old, state, "old-round")
    row = {"pause_id": state["pause_id"], "pause_generation": 1, "root_task_id": WORK, "task_attempt": 1,
           "scope": "global", "reason": "budget", "rail": budget_pause.RAIL_GLOBAL_EXHAUSTED,
           "state": budget_pause.STATE_PAUSED, "source_ref": source, "execution_drive_root": str(root),
           "exact_continuation": True}
    budget_pause.set_budget_pause(root, WORK, row)
    task_row = {"id": WORK, "type": "task", "chat_id": 0, "root_task_id": WORK, "_attempt": 1,
                "_budget_pause": budget_pause.exact_pause_marker(row, default_root=WORK)}
    workers.PENDING[:] = [task_row]
    saved_settings(monkeypatch, root, OUROBOROS_MODEL=OWN_MODEL, OPENAI_COMPATIBLE_BASE_URL=OWN[lane])
    result = queue_control.resume_budget_paused_task(WORK)
    assert result["ok"], result
    handoff = task_row["_budget_pause_resume"]
    grant = budget_pause.budget_pause_row(root, WORK)["grant"]
    assert grant["authority"] == "explicit_resume" and grant["grant_id"] == handoff["grant_id"]

    tools = ToolRegistry(repo_dir=tmp_path, drive_root=root)  # this process, as ``resume_paused_loop`` restores
    ctx = tools._ctx
    ctx.task_id, ctx.task_attempt, ctx.task_metadata = WORK, 1, {}
    ctx.active_model, ctx.active_use_local = GATEWAY_MODEL, False
    ctx.budget_drive_root, ctx.budget_pause_resume = root, handoff
    state = budget_pause.load_budget_pause(ctx)
    resolver, _effort = owner_wait.context_start_route(ctx, task, state, "high")
    ctx.context_fit_plan = plan(resolver)
    messages, trace, usage, seen = [], {}, {}, set()
    model, effort, use_local, mode, round_idx, fitted = budget_pause.resume_paused_loop(
        tools, state, messages, trace, usage, seen, budget_remaining_usd=5.0)
    assert round_idx == ROUND_IDX and usage["budget_pause_resume"]["grant_id"] == grant["grant_id"]
    assert budget_pause.budget_pause_row(root, WORK)["state"] == budget_pause.STATE_RESUMED
    with pytest.raises(ValueError, match="no live single-use grant"):
        budget_pause.load_budget_pause(ctx, handoff)
    prepare_legacy_round(usage, round_idx)
    model, use_local, effort, fitted, mode = bind_round_route(
        tools, messages, (model, use_local, effort), fitted, mode, "max", [])
    assert (model, use_local) == (OWN_MODEL, False) and not legacy_resume_held(usage, WORK, ROUND_IDX)
    limit = _RoundLimitContext(messages=messages, llm=LLMClient(api_key="unused"), active_model=model,
                               active_effort=effort, max_retries=3, drive_logs=root / "logs", task_id=WORK,
                               round_idx=ROUND_IDX, event_queue=None, accumulated_usage=usage, task_type="task",
                               active_use_local=use_local, max_rounds=None, drive_root=root, tools=tools,
                               llm_trace=trace, owner_msg_seen=seen, tool_schemas=[])
    limit.budget_tail = "no_tool"

    def send(accumulated):
        return loop_llm_call.call_llm_with_retry(
            limit.llm, messages, model, copy.deepcopy(TOOLS), effort, 3, root / "logs", WORK, ROUND_IDX,
            queue.Queue(), accumulated, send_clock_policy=POLICY, max_tokens=128)

    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id=WORK, root_task_id=WORK)), \
            working_checkpoint.model_call_scope(limit):
        message, _cost = send(usage)
        assert message and message["content"]
        if old_round:
            [claimed] = persisted
            [attempt] = attempt_rows_in_start_order(root)
            claim = claimed["_legacy_resume_send"]
            assert claim["attempt_id"] == attempt["attempt_id"] and claim["grant_id"] == grant["grant_id"]
            assert send(claimed) == (None, None) and attempt_rows_in_start_order(root) == [attempt]
    if old_round:
        assert chats == [(OWN_HOST, True)] and not legacy_resume_held(usage, WORK, ROUND_IDX)
        assert not {"_transport_deaths", "_legacy_resume_send"} & set(usage) and not local_role_order._records
    else:
        assert chats == [(OWN_HOST, False), (OWN_HOST, True)] and local_role_order._records
