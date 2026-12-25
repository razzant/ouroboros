"""Calls share ordinary post-task synthesis; lost live authority still refuses."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_call_task_lifecycle import direct_call as direct_call
from tests.test_host_notice import chat as chat


@pytest.mark.parametrize("call", [False, True])
def test_admitted_calls_and_text_dispatch_the_same_post_task_work(direct_call, tmp_path, monkeypatch, call):
    from ouroboros import agent_task_pipeline as pipeline
    from supervisor import worker_chat_lane

    calls = []
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *args, **kwargs: calls.append(kwargs))
    metadata = {"execution_transport": direct_call.turn.request} if call else {}
    # The admitted seed (``handle_chat_direct`` mints it for a text turn and a live call alike; the call's
    # transport rides its metadata): the post-task policy reads the task, never the carrier.
    task = worker_chat_lane._seed_task(1, "Conversation", None, None, metadata)
    if call:
        task["model"], task["use_local_model"] = direct_call.turn.model, False  # as run_inline_turn stamps a call
    pipeline.emit_task_results(
        SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None, [], task,
        "Conversation ended.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []}, 0.0, tmp_path / "logs")
    assert len(calls) == 1
    assert not task.get("_skip_post_task_synthesis")


@pytest.mark.parametrize(("case", "seam"), [
    ("text", "recovery"),
    ("live", "preparation"),
    ("missing", "preparation"),
    ("mismatched", "recovery"),
    ("closed", "preparation"),
    ("owner_stop", "preparation"),
])
def test_only_restart_refusals_add_a_synthesis_skip(direct_call, seam, case):
    from ouroboros.agent import OuroborosAgent
    from ouroboros.realtime_turn import recovery_refusal

    turn = direct_call.turn
    task = {"id": "synthetic-task", "metadata": {}}
    if case != "text":
        task["metadata"]["execution_transport"] = dict(turn.request)
    if case == "mismatched":
        task["metadata"]["execution_transport"]["call_id"] = "another-call"
    if case == "closed":
        turn._closed = True
    if case == "owner_stop":
        task["_skip_post_task_synthesis"] = True
    active_turn = None if case in {"text", "missing"} else turn
    refused = case in {"missing", "mismatched", "closed"}
    if seam == "recovery":
        assert recovery_refusal(task, active_turn) == ("realtime_restart_required" if refused else "")
    else:
        class OrdinaryPreparation(Exception):
            pass
        def drive_path(name):
            raise OrdinaryPreparation(name)  # stop at the next ordinary step, before context/provider work
        agent = SimpleNamespace(env=SimpleNamespace(drive_path=drive_path), _realtime_turn=active_turn)
        if refused:
            assert OuroborosAgent._prepare_task_context(agent, task, {}) == (
                None, [], {"realtime_refusal": "realtime_restart_required"})
        else:
            with pytest.raises(OrdinaryPreparation):
                OuroborosAgent._prepare_task_context(agent, task, {})
    assert bool(task.get("_skip_post_task_synthesis")) is (refused or case == "owner_stop")


def test_missing_call_port_keeps_a_translatable_system_refusal(chat, monkeypatch, tmp_path):
    from ouroboros import agent as agent_module, i18n_memory, ui_translation
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.gateway import ui_i18n
    from ouroboros.host_notice import notice_line
    from supervisor import message_bus
    from tests._store_shared import read_result

    repo, root = tmp_path / "repo", chat.root
    repo.mkdir()
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(agent_module, "run_llm_loop", lambda **_: pytest.fail("a lost call must not send a model request"))
    monkeypatch.setattr(i18n_memory, "current_language", lambda: "ru")
    monkeypatch.setattr(ui_translation, "on_language_event", lambda *_: None)
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])
    agent = OuroborosAgent(Env(repo_dir=repo, drive_root=root))
    task = {"id": "lost-call", "type": "task", "chat_id": 1, "text": "Resume saved call",
            "metadata": {"execution_transport": {"kind": "live_conversation", "call_id": "unavailable-port"}}}
    events = agent._handle_task_scoped(task)
    [event] = [row for row in events if row["type"] == "send_message"]
    phrase = "This call cannot resume here. Start a new call in the room."
    result = read_result(root, task["id"])
    assert result["result"] == event["text"] == event["terminal_record"] == phrase
    assert result["reason_code"] == "realtime_restart_required" and result["status"] == "failed"
    assert result["outcome_axes"]["execution"]["status"] == "infra_failed"
    assert event["role"] == "system" and event["terminal_origin"] == "host_notice"
    assert event["progress_meta"]["notice"] == {"code": "realtime_restart_required"}
    assert task["_skip_post_task_synthesis"]
    message_bus.send_with_budget(1, event["text"], role=event["role"], progress_meta=event["progress_meta"], local_only=True)
    [frame] = [frame for frame in chat.frames if frame.get("notice")]
    assert frame["notice"]["line"] == phrase
    [(key, pending)] = i18n_memory.take_pending(root, "ru", 20)
    assert key == pending["context"]["source"] == phrase
    ui_i18n._regenerate_sync(root, {"language": "ru"})
    assert phrase in dict(i18n_memory.take_pending(root, "ru", i18n_memory.MAX_PENDING))

    def seed(doc):
        i18n_memory.apply_generated(doc, {phrase: {"text": "Начни новый звонок в этой комнате."}}, model="fixture")
        return doc

    i18n_memory.update_memory(root, "ru", seed, create=True)
    assert notice_line(frame, "ru", drive_root=root) == "Начни новый звонок в этой комнате."


@pytest.mark.parametrize("call", [False, True])
def test_presence_calls_keep_the_text_turn_post_task_policy(direct_call, tmp_path, call):
    from ouroboros.presence_runner import PresenceTurnGate, run_presence_turn
    from tests.test_presence_runner import _admission, _event, _terminal

    repo, data = tmp_path / "repo", tmp_path / "presence-data"
    repo.mkdir()
    data.mkdir()
    captured = []
    class Agent:
        def handle_task(self, task):
            captured.append(task)
            _terminal(data, task, "Reply")
            return [{"type": "presence_result", "outcome": "message", "text": "Reply", "work_ref": ""}]
    turn = direct_call.turn
    turn.spec = replace(turn.spec, presence_binding_id=_admission().binding_id)
    result = run_presence_turn(admission=_admission(), event=_event(), repo_dir=repo, drive_root=data,
                               agent_factory=lambda **kwargs: Agent(), gate=PresenceTurnGate(2),
                               live_turn=turn if call else None)
    assert result.outcome == "message"
    assert not captured[0].get("_skip_post_task_synthesis")
