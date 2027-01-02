"""#572: the window the VLM tool selects from its task deadline also bounds the send its tracked child makes.

The real tool body and parent arithmetic, child IPC, ``LLMClient.vision_query``, recovery driver, accounting and
OpenAI SDK. The tracked-process cases run a separate interpreter with a synthetic clock and transport.
The execution and control cases exercise the same IPC in a fresh context or simulate a tracked command ending.
"""
import contextlib
import json
import queue
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import deadline_utils, model_wait
from ouroboros import usage_accounting as ua
from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.tools import vision
from ouroboros.transport_custody import outcome_unknown_on_chain
from tests._usage_store_testing import ledger_rows

# Not serial: each child is this test's own tracked process over tmp-owned data, and every module global it
# replaces is restored by monkeypatch; no port, shared file or process outlives the test.

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII="
MODEL = "openai-compatible::vision-fixture"
SUBSCRIPTION = "claudexor::fixture=image-model"
NOW = 1000.0  # the parent's clock while the tool selects the call's window
# The tool keeps the 120 s finalization grace and two 30 s settlement margins: this window ends at 1120.
DEADLINE = NOW + 120 + 2 * 30 + 120
GATEWAY_FIXTURE = Path(__file__).with_name("test_vision_model_wait.py")


def _install_child(spec_path):
    """Runs in the tracked child before ``child_main``: its clock starts where the parent's stood plus the
    child's own start-up, recording its candidate spends more of it, and the SDK's transport is in memory."""
    import socket

    import httpx

    from ouroboros import llm_claudexor as transport
    from ouroboros import net_transport, observability, pricing
    from ouroboros.llm import LLMClient
    from ouroboros.tools import vision_process

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    if spec["gateway"]:
        import runpy

        runpy.run_path(str(GATEWAY_FIXTURE))["_install_child_fixture"](spec["mode"], spec["events"])
    now = [spec["child_start"]]

    def event(kind, **fields):
        with open(spec["events"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": kind, "now": now[0], **fields}) + "\n")

    deadline_utils.utc_now = lambda: datetime.fromtimestamp(now[0], timezone.utc)
    deadline_utils.time = SimpleNamespace(time=lambda: now[0])
    model_wait.monotonic_now = lambda slot=None: now[0]
    persist = observability.persist_physical_candidate

    def recorded(*args, **kwargs):
        result = persist(*args, **kwargs)
        now[0] += spec["recording_sec"]
        event("recorded")
        return result

    observability.persist_physical_candidate = recorded
    if spec["control"] == "owner_pause":
        from ouroboros.owner_pause import install_fence

        mark_dispatched = ua.mark_dispatched

        def pause_before_claim(reservation, **kwargs):
            # Preparation (including any upload) is complete. The real claim must now refuse the send.
            install_fence(reservation.drive_root, reservation.scope.root_task_id, request_id="pause-before-claim")
            return mark_dispatched(reservation, **kwargs)

        ua.mark_dispatched = pause_before_claim
    if spec["gateway"]:
        publish = vision_process._private_json

        def published(path, value):  # the custody receipt written after the handoff, right before the create
            publish(path, value)
            if path.name == "receipt.json" and not value["custody"]["operation_id"]:
                now[0] += spec["claim_sec"]

        vision_process._private_json = published
        if spec.get("admit_sec"):
            admit = transport.claudexor_credit_dispatch.admit_raw_create

            def slow_admission(invocation):
                admit(invocation)
                now[0] += spec["admit_sec"]

            transport.claudexor_credit_dispatch.admit_raw_create = slow_admission
        gateway = transport.ensure_owned_gateway()
        create = gateway.create_model_operation

        def created(*args, **kwargs):
            try:
                return create(*args, **kwargs)
            finally:
                now[0] += spec["create_sec"]

        gateway.create_model_operation = created
    if spec["failure"] == "before_reservation":
        def unrelated(_request):
            raise RuntimeError("unrelated failure with no receipt")

        ua.reserve_attempt = unrelated
    if spec["failure"] == "release":  # the ledger cannot record that a claimed attempt went unsent
        ua.release_pre_dispatch_attempt = lambda *_a, **_k: False
    if spec["failure"] == "after_create":
        observe = transport._ModelInvocation.observe_operation

        def failing(self, *, accepted=False, phase=""):
            if accepted:
                raise RuntimeError("unrelated failure after the create")
            return observe(self, accepted=accepted, phase=phase)

        transport._ModelInvocation.observe_operation = failing

    def respond(request):
        event("http", path=request.url.path, timeout=dict(request.extensions["timeout"]))
        if spec["control"] == "stop":
            from tests._task_controls import ask_to_stop

            ask_to_stop(ua.current_usage_scope().drive_root, "image-task")
            time.sleep(10)  # guard for a broken parent: only the tracked Stop should end this send
        if spec.get("viewing_sec"):
            now[0] += spec["viewing_sec"]
            event("answered")
        return httpx.Response(200, json={
            "id": "generation", "object": "chat.completion", "created": 1, "model": "vision-fixture",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "one pixel"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}})

    net_transport.remote_httpx_transport = lambda *a, **k: httpx.MockTransport(respond)
    pricing.estimate_cost_optional = lambda *a, **k: None
    ua._reservation_cost = lambda request: 1.0
    LLMClient._get_supported_parameters = lambda *a, **k: None

    def offline(*_args, **_kwargs):
        raise OSError("the fixture child has no network")

    socket.socket.connect = offline


def at(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.fixture
def vlm(tmp_path, monkeypatch):
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import shell

    data, events, spec = tmp_path / "data", tmp_path / "events.jsonl", tmp_path / "child.json"
    data.mkdir()
    state = {"child_timeouts": [], "payloads": [], "terminals": []}
    original = shell._tracked_subprocess_run

    def run(argv, **kwargs):
        state["child_timeouts"].append(kwargs["timeout"])
        state["payloads"].append(json.loads(Path(argv[-1]).read_text(encoding="utf-8")))
        child = list(argv)
        child[2] = f"import runpy; runpy.run_path({__file__!r})['_install_child']({str(spec)!r}); " + argv[2]
        result = original(child, **kwargs)
        lines = [line for line in str(result.stdout or "").splitlines() if line.strip()]
        state["terminals"].append(json.loads(lines[-1]) if lines else None)
        return result

    monkeypatch.setattr(shell, "_tracked_subprocess_run", run)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(NOW, timezone.utc))
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=lambda: NOW, monotonic=time.monotonic))
    for key, value in {"OUROBOROS_DATA_DIR": str(data), "OUROBOROS_SETTINGS_PATH": str(data / "settings.json"),
                       "TOTAL_BUDGET": "100", "OUROBOROS_PER_TASK_COST_USD": "100",
                       "OUROBOROS_FINALIZATION_GRACE_SEC": "120", "OUROBOROS_VISION_CAPTION_TIMEOUT_SEC": "300",
                       "OPENAI_COMPATIBLE_BASE_URL": "https://vision.invalid/v1",
                       "OPENAI_COMPATIBLE_API_KEY": "fixture"}.items():
        monkeypatch.setenv(key, value)

    def prepare_child(*, child_start=NOW, recording_sec=0.0, model=MODEL, **child):
        spec.write_text(json.dumps({"child_start": child_start, "recording_sec": recording_sec, "events": str(events),
                                    "gateway": model == SUBSCRIPTION, "mode": "success", "claim_sec": 0, "create_sec": 0,
                                    "control": "", "failure": "", **child}), encoding="utf-8")

    def call(*, deadline=None, model=MODEL, tool=vision._vlm_query, execution=None, **child):
        write_task_result(data, "image-task", "running", root_task_id="image-task")
        prepare_child(model=model, **child)
        ctx = SimpleNamespace(task_id="image-task", task_metadata={"deadline_at": at(deadline)} if deadline else {},
                              model_wait_context=model_wait.current_model_wait(),
                              event_queue=None, task_attempt=None, _accumulated_usage=None, current_task_type="task",
                              browser_state=SimpleNamespace(last_screenshot_b64=PNG))
        if execution:
            ctx.task_metadata["execution_timeout_sec"] = execution
        arguments = {} if tool is vision._analyze_screenshot else {"image_base64": PNG}
        with ua.usage_scope(ua.UsageScope(drive_root=data, task_id="image-task", root_task_id="image-task")):
            return tool(ctx, "Describe this pixel", model=model, **arguments)

    return SimpleNamespace(call=call, prepare_child=prepare_child, state=state, events=events, data=data)


def sent(env):
    return [row["timeout"] for row in _events(env.events) if row["kind"] == "http"]


def test_the_child_sends_with_what_is_left_of_the_selected_window(vlm):
    """The tool selects 120 s; starting the child takes 5 s and recording its candidate 10 s more. The child
    used to keep the whole 120 s socket timeout: only that relative number crossed the process boundary."""
    assert "one pixel" in vlm.call(deadline=DEADLINE, child_start=NOW + 5, recording_sec=10)
    assert [timeout["read"] for timeout in sent(vlm)] == [105.0]
    assert vlm.state["child_timeouts"] == [120.0 + 30]  # the parent's own wait is unchanged


@pytest.mark.parametrize("start,recording,ledger", [
    (5, 120, ["released"]),  # recording its candidate spends the rest: the reserved attempt is released
    (130, 0, []),            # its start-up alone outlasts the window: nothing is even reserved
])
def test_a_window_spent_before_the_child_sends_sends_nothing(vlm, start, recording, ledger):
    """Before the fix the child sent anyway, with the whole 120 s socket timeout, after the window had ended."""
    result = vlm.call(deadline=DEADLINE, child_start=NOW + start, recording_sec=recording)
    assert sent(vlm) == []
    assert "VLM_QUERY_FAILED" in result and "deadline" in result
    assert [row["state"] for row in ledger_rows(vlm.data)] == ledger
    assert vlm.state["terminals"][0]["kind"] == "error"  # this route's IPC is unchanged


def test_an_ordinary_child_keeps_its_plain_failure_for_any_refusal(vlm):
    result = vlm.call(control="owner_pause")
    assert "VLM_QUERY_FAILED" in result and "owner_pause" in result and sent(vlm) == []
    assert vlm.state["terminals"][0]["kind"] == "error"


def test_without_a_deadline_the_socket_timeout_never_becomes_a_lifetime(vlm, monkeypatch):
    monkeypatch.setenv("OUROBOROS_VISION_CAPTION_TIMEOUT_SEC", "90")
    monkeypatch.setenv("OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC", "900")
    assert "one pixel" in vlm.call(child_start=NOW + 100, recording_sec=10_000, viewing_sec=720)
    assert [timeout["read"] for timeout in sent(vlm)] == [900.0]
    assert vlm.state["child_timeouts"] == [None]
    assert "caller_dispatch_deadline_ts" not in vlm.state["payloads"][0]
    assert _events(vlm.events)[-1]["now"] == NOW + 100 + 10_000 + 720
    assert ledger_states(vlm) == ["settled"]


def test_explicit_execution_reserves_both_margins_and_finalization_before_admission(vlm):
    assert "one pixel" in vlm.call(execution=300, child_start=NOW + 5, recording_sec=10)
    assert [timeout["read"] for timeout in sent(vlm)] == [105.0]
    assert vlm.state["child_timeouts"] == [150.0]
    assert "window exhausted" in vlm.call(execution=180)
    assert len(vlm.state["payloads"]) == 1


@pytest.mark.parametrize("model", [MODEL, SUBSCRIPTION])
@pytest.mark.parametrize("explicit", [True, False], ids=["task", "installation"])
def test_suspension_spends_the_window_but_recorded_pauses_do_not(vlm, monkeypatch, model, explicit):
    from ouroboros import config
    from ouroboros.tools import vision_process

    clock = SimpleNamespace(wall=NOW + 50, mono=5000.)
    times = SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono)
    monkeypatch.setattr(model_wait, "time", times)
    monkeypatch.setattr(deadline_utils, "time", times)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock.wall, timezone.utc))
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: 900)
    calls = []
    monkeypatch.setattr(vision_process, "run_vision_child", lambda **kw: calls.append(kw) or ("ok", {}))
    task = {"id": "image-task", "_execution_consumed_sec": 15}
    if explicit:
        task["execution_timeout_sec"] = 600
    with model_wait.task_model_wait_scope(task=task, drive_root=vlm.data,
                                          event_queue=None, worker_slot_held=False) as frame:
        frame.tool_context = SimpleNamespace(task_started_at=NOW, task_metadata=task)
        frame.restore_continuation({"quota_clock": {"elapsed_sec": 10}}, started_at=NOW, budget_paused_sec=20)
        clock.wall += 90
        clock.mono += 60  # 30 s of system sleep
        assert vlm.call(model=model, execution=task.get("execution_timeout_sec")) == "ok"
        end = NOW + (600 - 180 if explicit else 900) - 15 + 10 + 20
        assert calls[0]["caller_dispatch_deadline_ts"] == end
        assert calls[0]["child_timeout"] == end - clock.wall + 30
        assert calls[0]["child_end_ts"] == end + 30
        clock.wall = end  # sleep through the rest, with monotonic unchanged
        assert "window exhausted" in vlm.call(model=model, execution=task.get("execution_timeout_sec"))
        assert len(calls) == 1


@pytest.mark.parametrize("model", [MODEL, SUBSCRIPTION])
def test_sleep_in_a_running_child_spends_the_process_margin_too(vlm, monkeypatch, model):
    from ouroboros.tools import shell
    from ouroboros.tools.shell_process import CommandStopped

    clock = [NOW]
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=lambda: clock[0]))

    def run(argv, *, stop, timeout, **kwargs):
        assert timeout == 150
        clock[0] += 149
        assert not stop()  # the send deadline has passed, the process can still settle
        clock[0] += 1
        assert stop()
        raise CommandStopped(argv, "", "", exit_observed=True)

    monkeypatch.setattr(shell, "_tracked_subprocess_run", run)
    if model == SUBSCRIPTION:
        with pytest.raises(ClaudexorModelError) as caught:
            vlm.call(model=model, execution=300)
        assert caught.value.code == "model_outcome_unknown"
    else:
        assert "did not settle" in vlm.call(model=model, execution=300)


def test_a_switch_recomputes_the_transport_and_stop_path_for_the_next_attempt(vlm, monkeypatch):
    from ouroboros.tools import vision_process

    seen = []

    def attempt(**kwargs):
        seen.append((kwargs["model"], kwargs["timeout"], kwargs["child_timeout"], callable(kwargs.get("stop"))))
        if kwargs["subscription"]:
            refusal = ClaudexorModelNotDispatched({"code": "subscription_window_exhausted"}, model_role="vision")
            refusal.physical_attempt_capture = ua.PhysicalAttemptCapture("first", SUBSCRIPTION, "claudexor", "released", "opaque")
            raise refusal
        return "second route", {}

    monkeypatch.setattr(vision_process, "run_vision_child", attempt)
    monkeypatch.setenv("OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC", "900")
    with model_wait.task_model_wait_scope(task={"id": "image-task"}, drive_root=vlm.data,
                                          event_queue=None, worker_slot_held=False) as owner:
        def switch(_client, error, values):
            assert error.code == "subscription_window_exhausted"
            owner.overrides["vision"] = {"model": "anthropic::fixture", "use_local": False, "model_account_override": ""}
            return {**values, **owner.overrides["vision"]}

        monkeypatch.setattr(owner, "wait", switch)
        assert vlm.call(model=SUBSCRIPTION) == "second route"
    assert seen == [(SUBSCRIPTION, 900, None, False), ("anthropic::fixture", 120, None, True)]


@pytest.mark.parametrize("pooled", [False, True], ids=["direct-chat", "pooled-presence"])
def test_stop_reaches_one_live_api_child_and_only_its_dispatched_attempt(vlm, monkeypatch, pooled):
    from ouroboros.tools.shell_process import CommandStopped

    task = {"id": "image-task", "_is_direct_chat": not pooled, "_presence_turn": pooled,
            "_execution_owner": {"lane": "conversation", "kind": "presence" if pooled else "direct"}}
    monkeypatch.setenv("OUROBOROS_TASK_ABS_CEILING_SEC", "900")
    with model_wait.task_model_wait_scope(task=task, drive_root=vlm.data, event_queue=None, worker_slot_held=pooled):
        with pytest.raises(ModelWaitInterrupted) as stopped:
            vlm.call(control="stop", tool=vision._analyze_screenshot if pooled else vision._vlm_query)
    assert stopped.value.control_reason == "cancelled"
    assert isinstance(stopped.value.previous_error, CommandStopped) and stopped.value.previous_error.exit_observed
    assert vlm.state["child_timeouts"] == [None] and len(sent(vlm)) == 1
    [attempt] = ledger_rows(vlm.data)
    assert attempt["state"] == "dispatched"
    assert attempt["interruption_cause"] == "cancelled"
    pending = ua.AttemptReservation(attempt["attempt_id"], vlm.data, attempt["model"], attempt["provider"], None)
    ua.settle_attempt(pending, {"prompt_tokens": 2, "completion_tokens": 1}, cost_usd=.25, cost_final=True)
    [late] = ledger_rows(vlm.data)
    assert late["state"] == "settled" and float(late["cost_usd"]) == .25


@pytest.mark.parametrize("state", ["dispatched", "settled", "unbound"])
def test_host_timeout_needs_the_same_child_and_an_open_attempt(tmp_path, monkeypatch, state):
    import subprocess
    from ouroboros import usage_store
    from ouroboros.tools import shell, vision_process

    evidence = []
    row = {"task_id": "vision-task", "state": "settled" if state == "settled" else "dispatched", "revision": 7}

    def hold(root, *, timeout_sec, migrate):
        assert root == tmp_path and timeout_sec == 0 and not migrate
        return contextlib.nullcontext(SimpleNamespace(
            commit=lambda *, wait_sec: evidence.append(wait_sec),
            attempt=lambda aid: row if aid == "one" else None,
            record_evidence=lambda aid, fields, *, expected_revision: evidence.append((aid, fields, expected_revision))))

    def expire(argv, **kwargs):
        path = Path(argv[-1])
        receipt_id = json.loads(path.read_text(encoding="utf-8"))["_receipt_id"]
        capture = ua.PhysicalAttemptCapture("one", MODEL, "fixture", "dispatched", "opaque")
        vision_process._private_json(path.with_name("receipt.json"), {
            "receipt_id": "another" if state == "unbound" else receipt_id, "custody": None, "capture": asdict(capture)})
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(usage_store, "hold", hold)
    monkeypatch.setattr(shell, "_tracked_subprocess_run", expire)
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="vision-task")), pytest.raises(TimeoutError):
        vision_process.run_vision_child(child_timeout=10, subscription=False)
    assert evidence == ([("one", {"interruption_cause": "host_timeout"}, 7), 0] if state == "dispatched"
                        else [0] if state == "settled" else [])


def gateway_calls(env):
    return [row["kind"] for row in _events(env.events) if row["kind"] in {"upload", "create", "lookup", "generation", "ack", "cancel"}]


def ledger_states(env):
    return [row["state"] for row in ledger_rows(env.data)]


def test_an_unbounded_subscription_call_still_gets_no_bound(vlm):
    """No task deadline and no execution window: no child timeout and no deadline crosses to the child."""
    assert "pixels read exactly once" in vlm.call(model=SUBSCRIPTION, child_start=NOW + 10_000)
    assert vlm.state["child_timeouts"] == [None]
    assert "caller_dispatch_deadline_ts" not in vlm.state["payloads"][0]
    assert gateway_calls(vlm) == ["upload", "create", "generation", "ack"]


@pytest.mark.parametrize("deadline,bound", [(None, NOW + 50), (DEADLINE, NOW + 50), (NOW + 200, NOW + 20)])
def test_the_tighter_window_reaches_the_subscription_child(vlm, monkeypatch, deadline, bound):
    from ouroboros.tools import vision_process

    calls = []
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: 50.0)
    monkeypatch.setattr(vision_process, "run_vision_child", lambda **kw: calls.append(kw) or ("ok", {}))
    assert vlm.call(model=SUBSCRIPTION, deadline=deadline) == "ok"
    assert calls[0]["child_timeout"] == bound - NOW + 30
    assert calls[0]["caller_dispatch_deadline_ts"] == bound


@pytest.fixture
def subscription_engine(vlm, monkeypatch):
    """Keep the child IPC and a fresh context, with an in-memory engine on the other end."""
    from ouroboros import llm_capability_policy, llm_claudexor, pricing
    from tests._native_model_testing import Gateway
    from tests._vision_media_fixtures import own_vision_process

    engine = Gateway()
    monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", lambda **kw: engine)
    monkeypatch.setattr(llm_capability_policy, "read_owned_gateway", lambda **kw: engine)
    monkeypatch.setattr(llm_claudexor.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.001)
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_: pytest.fail("no live prices"))
    own_vision_process(monkeypatch)
    return engine


@pytest.mark.parametrize("mode", ["late-start", "rejoin", "poll"])
def test_subscription_execution_cutoff_only_binds_first_create(vlm, subscription_engine, monkeypatch, mode):
    from ouroboros.tools import shell
    from tests._native_model_testing import MODEL as native

    engine = subscription_engine
    run, create = shell._tracked_subprocess_run, engine.create_model_operation
    clock = [NOW]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock[0], timezone.utc))
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=lambda: clock[0]))

    def start(argv, **kwargs):
        assert kwargs["timeout"] == 35
        clock[0] += 10 if mode == "late-start" else 1
        return run(argv, **kwargs)

    def accepted(*args, **kwargs):
        try:
            return create(*args, **kwargs)
        finally:
            clock[0] += 10
            engine.pending = False

    engine.lose_create, engine.pending = mode == "rejoin", mode == "poll"
    monkeypatch.setattr(engine, "create_model_operation", accepted)
    monkeypatch.setattr(shell, "_tracked_subprocess_run", start)
    text = vlm.call(model=native, execution=185)
    if mode == "late-start":
        assert "VLM_QUERY_FAILED" in text and "deadline" in text
        assert not engine.uploads and not engine.creates and not ledger_rows(vlm.data)
    else:
        assert len(engine.creates) == 1 and engine.lookups == (engine.creates if mode == "rejoin" else [])
        if mode == "poll":
            assert engine.reads == ["op-0"]
        assert engine.acks and not engine.cancels and ledger_states(vlm) == ["settled"]


@pytest.mark.parametrize("letter,cause", [("owner_requested_finalization", "cancelled"), ("deadline", "host_timeout"),
                                          ("absolute_ceiling", "host_timeout"), ("deadline in prose", None)])
def test_finalization_keeps_its_control_and_records_only_the_observed_cause(
        vlm, subscription_engine, monkeypatch, letter, cause):
    from ouroboros import cancel_intents, owner_mailbox
    from supervisor.owner_stop import owner_stop_control_id
    from tests._native_model_testing import MODEL as native

    engine = subscription_engine
    engine.pending = True
    poll = engine.get_model_operation

    def read(*args, **kwargs):
        if not engine.reads:
            mid = "finalize"
            if letter == "owner_requested_finalization":
                intent = cancel_intents.request_cancel(vlm.data, "image-task",
                                                      requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
                mid = owner_stop_control_id(intent)
            assert owner_mailbox.write_owner_message(vlm.data, letter, "image-task", msg_id=mid,
                                                    kind=owner_mailbox.KIND_FINALIZE_NOW)
        assert len(engine.reads) < 500
        return poll(*args, **kwargs)

    monkeypatch.setattr(engine, "get_model_operation", read)
    with model_wait.task_model_wait_scope(task={"id": "image-task"}, drive_root=vlm.data,
                                          event_queue=None, worker_slot_held=False):
        with pytest.raises(ModelWaitInterrupted) as stopped:
            vlm.call(model=native)
    assert stopped.value.control_reason == "finalize_requested"
    assert engine.cancels == [("op-0", "host_cancelled")] and len(engine.creates) == 1
    [row] = ledger_rows(vlm.data)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None
    assert row.get("interruption_cause") == cause


@pytest.mark.parametrize("source,cause", [("owner_restart", "app_restart"), ("owner", "cancelled")])
@pytest.mark.parametrize("subscription", [False, True], ids=["api", "subscription"])
def test_inline_stop_retains_the_origin_that_interrupted_vision(
        vlm, subscription_engine, monkeypatch, source, cause, subscription):
    from ouroboros import cancel_intents
    from ouroboros.tools import shell, vision_process
    from ouroboros.tools.shell_process import CommandStopped
    from tests._native_model_testing import MODEL as native

    def stop_turn():
        cancel_intents.request_cancel(vlm.data, "image-task", source=source, reason="same words")

    if subscription:
        engine = subscription_engine
        engine.pending = True
        poll = engine.get_model_operation

        def read(*args, **kwargs):
            if not engine.reads:
                stop_turn()
            assert len(engine.reads) < 500  # fail a missing control instead of polling forever
            return poll(*args, **kwargs)

        monkeypatch.setattr(engine, "get_model_operation", read)
    else:
        def run(argv, *, stop, **kwargs):
            path = Path(argv[-1])
            reservation = ua.reserve_attempt(ua.AttemptRequest(model=MODEL, provider="fixture", reservation_usd=1))
            ua.mark_dispatched(reservation)
            capture = ua.PhysicalAttemptCapture(reservation.attempt_id, MODEL, "fixture", "dispatched", "opaque")
            vision_process._private_json(path.with_name("receipt.json"), {
                "receipt_id": json.loads(path.read_text())["_receipt_id"], "custody": None, "capture": asdict(capture)})
            stop_turn()
            assert stop() is True
            raise CommandStopped(argv, "", "", exit_observed=True)

        monkeypatch.setattr(shell, "_tracked_subprocess_run", run)

    with model_wait.task_model_wait_scope(task={"id": "image-task"}, drive_root=vlm.data,
                                          event_queue=None, worker_slot_held=False):
        with pytest.raises(ModelWaitInterrupted) as stopped:
            vlm.call(model=native if subscription else MODEL)
    assert stopped.value.control_reason == "cancelled"
    if subscription:
        assert engine.cancels == [("op-0", "host_cancelled")] and len(engine.creates) == 1
    [row] = ledger_rows(vlm.data)
    assert row["state"] == ("unresolved" if subscription else "dispatched")
    assert row["interruption_cause"] == cause


def test_a_subscription_call_with_time_left_runs_and_its_window_never_cancels_it(vlm):
    """15 s of the 120 s are spent before a timely create; 200 s more pass while the operation runs. The bound
    only admits the send: the running operation keeps its custody, polls to its end and settles."""
    text = vlm.call(model=SUBSCRIPTION, deadline=DEADLINE, child_start=NOW + 5, recording_sec=10,
                    mode="slow", create_sec=200)
    assert "pixels read exactly once" in text
    assert vlm.state["child_timeouts"] == [120.0 + 30]
    assert vlm.state["payloads"][0]["caller_dispatch_deadline_ts"] == 1120.0
    assert gateway_calls(vlm) == ["upload", "create", "generation", "ack"]
    assert ledger_states(vlm) == ["settled"]


@pytest.fixture
def slow_parent(monkeypatch, vlm):
    """Spend 3 s per read and per execution-window lookup during preparation only.
    Once the payload crosses, polling the subprocess must not advance this fake clock."""
    clock = [NOW]

    def read():
        now = clock[0]
        if not vlm.state["payloads"]:
            clock[0] += 3
        return now

    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(read(), timezone.utc))
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=read))
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: clock.__setitem__(0, clock[0] + 3) or 500.0)
    return clock


@pytest.mark.parametrize("model", [MODEL, SUBSCRIPTION], ids=["api", "subscription"])
def test_the_child_window_is_the_deadline_less_the_reserve_however_long_the_parent_takes(vlm, slow_parent, model):
    """The bound used to be re-projected at a later parent read as now + remaining, carrying the time between past
    the window. The instant itself, 1300 − 180 = 1120, now crosses, and the child takes no reserve again: started
    at 1020, the API child sends with exactly 100 s."""
    text = vlm.call(model=model, deadline=DEADLINE, child_start=NOW + 20)
    assert [timeout["read"] for timeout in sent(vlm)] == ([100.0] if model == MODEL else [])
    assert ("one pixel" if model == MODEL else "pixels read exactly once") in text and slow_parent[0] >= NOW + 6
    assert vlm.state["payloads"][0]["caller_dispatch_deadline_ts"] == 1120.0


@pytest.mark.parametrize("model", [MODEL, SUBSCRIPTION], ids=["api", "subscription"])
def test_a_child_starting_just_past_that_window_sends_nothing(vlm, slow_parent, model):
    """At 1121 the window has ended, though a bound re-projected after the parent's own reads had not."""
    result = vlm.call(model=model, deadline=DEADLINE, child_start=1121)
    assert "VLM_QUERY_FAILED" in result and "deadline" in result
    assert sent(vlm) == [] and "create" not in gateway_calls(vlm) and ledger_states(vlm) == []


@pytest.mark.parametrize("owned,spent,capture,ledger,gateway", [
    # Start-up alone outlasts the window: nothing is reserved or uploaded.
    (False, {"child_start": NOW + 130}, None, [], []),
    # Recording its candidate spends the rest: nothing is uploaded any more and the reservation is released.
    (False, {"child_start": NOW + 5, "recording_sec": 120}, "released", ["released"], []),
    # The owner boundary is a separate witness; after the claim the custody receipt spends the window.
    (True, {"child_start": NOW + 5, "claim_sec": 120}, "released", ["released"], ["upload"]),
], ids=["startup-bare", "recording-bare", "before-create-owner"])
def test_a_subscription_window_spent_before_the_create_is_an_unsent_tool_failure(
        vlm, owned, spent, capture, ledger, gateway):
    """The call's selected window is not the task's: admission past it is already a tool failure, and so is expiry
    while the child prepares. A real wait owner neither rewraps nor retries it and still reads no control afterwards.
    The capture is what happened: none before a reservation, a real release after one."""
    owner = (model_wait.task_model_wait_scope(task={"id": "image-task"}, drive_root=vlm.data, event_queue=None,
                                              worker_slot_held=False) if owned else contextlib.nullcontext())
    with owner as live:
        result = vlm.call(model=SUBSCRIPTION, deadline=DEADLINE, **spent)
        assert live is None or live.control_reason() is None
    assert "VLM_QUERY_FAILED" in result and "_PhysicalSendNotStarted" in result and "deadline" in result
    terminal = vlm.state["terminals"][0]
    assert (terminal["kind"], terminal["unknown"], terminal["control_reason"]) == ("send_refused", False, "deadline")
    assert (terminal["capture"] or {}).get("state") == capture
    assert getattr(ua.last_physical_attempt_capture(), "state", None) == capture
    assert gateway_calls(vlm) == gateway and ledger_states(vlm) == ledger
    assert len(vlm.state["payloads"]) == 1  # no retry


def test_the_screenshot_tool_reports_the_same_unsent_failure(vlm):
    result = vlm.call(model=SUBSCRIPTION, deadline=DEADLINE, child_start=NOW + 130, tool=vision._analyze_screenshot)
    assert "VLM_ANALYSIS_FAILED" in result and "_PhysicalSendNotStarted" in result
    assert vlm.state["terminals"][0]["kind"] == "send_refused" and gateway_calls(vlm) == []


@pytest.mark.parametrize("offset,claim_sec,admit_sec,capture", [(10, 0, 0, None), (-5, 10, 0, "released"), (-5, 0, 10, "released")],
                         ids=["startup", "before_create", "after_admission"])
def test_the_task_finishes_its_remaining_work_after_a_refused_send(vlm, monkeypatch, offset, claim_sec, admit_sec, capture):
    """A real loop round under a real wait owner, on the real clock with the deadline far off: only the child's own
    clock spends its window. The next round reads the failure and the model answers, with no forced finish."""
    from ouroboros.task_results import write_task_result
    from tests.test_billing_authority_unavailable import _loop_driver

    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.now(timezone.utc))
    monkeypatch.setattr(deadline_utils, "time", time)
    deadline = time.time() + 1800
    vlm.prepare_child(model=SUBSCRIPTION, child_start=deadline - 120 - 2 * 30 + offset, claim_sec=claim_sec, admit_sec=admit_sec)
    tid = "image-task"
    write_task_result(vlm.data, tid, "running", root_task_id=tid)
    loop, registry, _ = _loop_driver(vlm.data, monkeypatch, tid)
    registry._ctx.is_direct_chat = True
    registry._ctx.task_metadata = {"root_task_id": tid, "deadline_at": at(deadline)}
    sends, transcripts = [], []

    def model(call):
        first = not sends
        transcripts.append(list(call.messages))
        response = {"role": "assistant", "content": None if first else "Answered without the image."}
        if first:
            response["tool_calls"] = [{"id": "vlm-1", "type": "function", "function": {
                "name": "vlm_query", "arguments": json.dumps({
                    "prompt": "Describe this pixel", "image_base64": PNG, "model": SUBSCRIPTION})}}]
        ua.execute_physical_attempt(
            ua.AttemptRequest(model="fixture", provider="fixture", reservation_usd=0.1),
            lambda: sends.append(response) or response,
            extractor=lambda _response: ({"prompt_tokens": 1, "completion_tokens": 1}, 0.01, True))
        return response, 0.01, call.active_context_mode

    monkeypatch.setattr(loop, "_call_round_model", model)
    task = {"id": tid, "root_task_id": tid, "_attempt": 1, "_is_direct_chat": True}
    with ua.usage_scope(ua.UsageScope(drive_root=vlm.data, task_id=tid, root_task_id=tid,
                                      root_limit_usd=20, global_limit_usd=1000)), \
            model_wait.task_model_wait_scope(task=task, drive_root=vlm.data, event_queue=None, worker_slot_held=False):
        text, usage, trace = loop.run_llm_loop(
            messages=[{"role": "user", "content": "Describe this pixel"}], tools=registry,
            llm=SimpleNamespace(default_model=lambda: "fixture"), drive_logs=vlm.data / "logs",
            emit_progress=lambda *_a, **_k: None, incoming_messages=queue.Queue(),
            task_id=tid, drive_root=vlm.data, task_type="presence")
    assert text == "Answered without the image." and len(sends) == 2
    assert "forced_finalization" not in trace and usage.get("reason_code") != "deadline_local"
    tool_results = [str(row.get("content")) for row in transcripts[1] if row.get("role") == "tool"]
    assert len(tool_results) == 1 and "VLM_QUERY_FAILED" in tool_results[0] and "_PhysicalSendNotStarted" in tool_results[0]
    terminal = vlm.state["terminals"][0]
    assert terminal["kind"] == "send_refused" and (terminal["capture"] or {}).get("state") == capture
    assert "create" not in gateway_calls(vlm) and len(vlm.state["payloads"]) == 1


def test_a_lost_create_rejoins_its_operation_past_the_window(vlm):
    """Its first create may have been accepted, so only lookup can rejoin it."""
    text = vlm.call(model=SUBSCRIPTION, deadline=DEADLINE, child_start=NOW + 5, mode="lose_create", create_sec=200)
    assert "pixels read exactly once" in text
    assert gateway_calls(vlm) == ["upload", "create", "generation", "lookup", "ack"]
    assert ledger_states(vlm) == ["settled"]


def on_the_task_rail(error, root, monkeypatch):
    """The task loop's real reading of a decoded control; only its forced reply's composition is stubbed."""
    from ouroboros import loop_round_limits as limits

    monkeypatch.setattr(limits, "_drain_incoming_messages", lambda *_a, **_k: {})
    monkeypatch.setattr(limits._loop(), "_finalize_forced_services", lambda *_a: None)
    monkeypatch.setattr(limits._loop(), "_forced_fallback_result", lambda *_a, **_k: ("", {}, {}))
    ctx = SimpleNamespace(status_drive_root=root, drive_root=root, task_id="image-task", accumulated_usage={},
                          llm_trace={}, messages=[], incoming_messages=None, event_queue=None, owner_msg_seen=set(),
                          tools=SimpleNamespace(_ctx=None))
    return ctx.accumulated_usage, limits._handle_model_wait_control(ctx, error)[2]["forced_finalization"]


def test_the_task_owners_own_deadline_control_keeps_its_rail(vlm, monkeypatch):
    """Same word, other owner: the task's deadline reaches the child as its parent's control and ends the task there."""
    from ouroboros.tools import vision_process

    run_child = vision_process.run_vision_child

    def start_at_deadline(**kwargs):
        # The parent admitted the call. Its watcher sees the task deadline while the child still has time.
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(DEADLINE, timezone.utc))
        return run_child(**kwargs)

    monkeypatch.setattr(vision_process, "run_vision_child", start_at_deadline)
    with model_wait.task_model_wait_scope(task={"id": "image-task", "deadline_at": at(DEADLINE)},
                                          drive_root=vlm.data, event_queue=None, worker_slot_held=False):
        with pytest.raises(ModelWaitInterrupted) as interrupted:
            vlm.call(model=SUBSCRIPTION, deadline=DEADLINE, child_start=NOW + 5)
    terminal = vlm.state["terminals"][0]
    assert (terminal["kind"], terminal["control_reason"], terminal["capture"]["state"]) == (
        "not_dispatched", "deadline", "released")
    assert interrupted.value.control_reason == "deadline" and "create" not in gateway_calls(vlm)
    usage, forced = on_the_task_rail(interrupted.value, vlm.data, monkeypatch)
    assert usage["reason_code"] == "deadline_local" and forced["control_reason"] == "deadline"


def test_another_typed_refusal_crosses_with_its_own_reason(vlm):
    """Pause after the upload refuses the claim. The child releases its reservation and reports the control."""
    with pytest.raises(ModelWaitInterrupted) as refused:
        vlm.call(model=SUBSCRIPTION, control="owner_pause")
    assert refused.value.control_reason == "owner_pause" and vlm.state["terminals"][0]["kind"] == "interrupted"
    assert refused.value.physical_attempt_capture.state == "released" and not outcome_unknown_on_chain(refused.value)
    assert vlm.state["child_timeouts"] == [None]
    assert gateway_calls(vlm) == ["upload"] and ledger_states(vlm) == ["released"]


@pytest.mark.parametrize("failure,capture,gateway,ledger", [
    ("before_reservation", None, [], []),  # missing custody alone is no evidence that nothing was sent
    ("after_create", "unresolved", ["upload", "create", "generation"], ["unresolved"]),
])
def test_an_unrelated_child_failure_stays_an_unknown_outcome(vlm, failure, capture, gateway, ledger):
    with pytest.raises(ClaudexorModelError) as caught:
        vlm.call(model=SUBSCRIPTION, deadline=DEADLINE, child_start=NOW + 5, failure=failure)
    assert caught.value.code == "model_outcome_unknown" and not isinstance(caught.value, ClaudexorModelNotDispatched)
    assert vlm.state["terminals"][0]["kind"] == "error"
    assert getattr(getattr(caught.value, "physical_attempt_capture", None), "state", None) == capture
    assert gateway_calls(vlm) == gateway and ledger_states(vlm) == ledger
    assert len(vlm.state["payloads"]) == 1  # no retry


def test_a_refusal_with_an_attempt_it_could_not_release_stays_unknown(vlm):
    """Nothing was created, but the ledger holds an open attempt, so no unsent outcome is claimed over it."""
    with pytest.raises(ClaudexorModelError) as caught:
        vlm.call(model=SUBSCRIPTION, deadline=DEADLINE, child_start=NOW + 5, claim_sec=120, failure="release")
    assert caught.value.code == "model_outcome_unknown" and vlm.state["terminals"][0]["kind"] == "error"
    assert caught.value.physical_attempt_capture.state == "unresolved" and outcome_unknown_on_chain(caught.value)
    assert "create" not in gateway_calls(vlm) and ledger_states(vlm) == ["unresolved"]


@pytest.mark.parametrize("forged", [
    {"state": "dispatched"}, {"unknown": True},
], ids=["dispatched", "unknown_flag"])
def test_a_malformed_refused_send_stays_an_unknown_outcome(monkeypatch, forged):
    from ouroboros.tools import shell, vision_process

    def forge(argv, **_kwargs):
        capture = asdict(ua.PhysicalAttemptCapture("a", SUBSCRIPTION, "claudexor", forged.get("state", "released"), "opaque"))
        return SimpleNamespace(stdout=json.dumps({
            "receipt_id": json.loads(Path(argv[-1]).read_text(encoding="utf-8"))["_receipt_id"], "custody": None,
            "capture": capture, "kind": "send_refused", "text": "", "usage": {}, "ledger_attempt_ids": [], "error": "forged",
            "problem": {}, "operation_id": "", "model_role": "vision", "route": {}, "unknown": forged.get("unknown", False),
            "control_reason": forged.get("control_reason", "deadline"), "model_result": None}), stderr="", returncode=0)

    monkeypatch.setattr(shell, "_tracked_subprocess_run", forge)
    with pytest.raises(ClaudexorModelError) as caught:
        vision_process.run_vision_child(child_timeout=1.0, subscription=True, model_role="vision")
    assert caught.value.code == "model_outcome_unknown"
