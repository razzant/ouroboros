"""Controlled model engine in a real tracked child; never live auth/inference."""

from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import pytest
from jsonschema import ValidationError
from tests._store_shared import read_result


from ouroboros import usage_accounting as ua
from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched
from ouroboros.tools import vision, vision_process
from tests._openrouter_wire import _keepalive_wire, isolated  # noqa: F401 - fixture
from tests._safety_fixtures import settings_install as settings_install
from tests._usage_store_testing import ledger_rows
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture

MODEL = "claudexor::fixture=image-model"
ROUTE = {"source": "fixture", "model": "image-model", "credentialProfileId": "account-exact",
         "accountFingerprint": "fingerprint-exact"}
REF = {"resourceId": "resource-exact", "sha256": "sha256:" + "a" * 64, "sizeBytes": 100}


def _install_fast_wire(events_path):
    """Standalone child bootstrap. Keep the SDK and its real request, seal the network before loading the client."""
    import json
    import os

    import httpx
    import pytest
    from tests._socket_seal import block_network_except_socketpair

    patch = pytest.MonkeyPatch()
    block_network_except_socketpair(patch, lambda *_a, **_kw: pytest.fail("No network in the Vision child"))
    authorization = "Bearer " + os.environ["OPENAI_API_KEY"]
    from ouroboros import pricing, usage_accounting as ua
    from ouroboros.process_custody import current_custody_session_id
    from tests._openrouter_wire import _COMPLETION, _keepalive_wire

    def reply(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions" and body["model"] == "vision"
        assert request.headers["authorization"] == authorization
        with open(events_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "send", "pid": os.getpid(), "session": current_custody_session_id(),
                                     "tier": body.get("service_tier", "absent")}) + "\n")
        return httpx.Response(200, json={**_COMPLETION, "model": body["model"]})

    _keepalive_wire(patch, reply)
    pricing.estimate_cost_optional = ua.estimate_cost_optional = lambda *_a, **_kw: None
    ua._reservation_cost = lambda *_a, **_kw: 1.0


def _install_child_fixture(mode, events_path):
    """Patch only the gateway, retaining actual LLM/IPC/accounting code."""
    from ouroboros import llm_capability_policy, llm_claudexor as transport, pricing
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests._claudexor_input_fixtures import CATALOG, CLASSES, OPS

    def event(kind, **fields):
        with open(events_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": kind, **fields}) + "\n")

    class Gateway:
        operation = ""
        polls = 0
        lost = False
        profile = ""

        def operations(self, **_kwargs):
            if mode == "lose_create":
                return [{"method": "POST", "path": "/v2/model-operations/lookup"}]
            return OPS if mode.startswith("audio_") else []  # Legacy lacks inline inputs.

        def list_model_sources(self, **_kwargs):
            if mode == "audio_stalls":  # answered only after the parent's Stop has crossed
                event("asked")
                time.sleep(3)
            return {"sources": [{"id": "fixture", "inputClasses": CLASSES}]}

        def list_source_models(self, source, account, *, requested_model, **_kwargs):
            if mode == "audio_stalls":
                event("daemon_model")
            profile = account or ROUTE["credentialProfileId"]
            return {**CATALOG, "source": source, "credentialProfileId": profile,
                    "accountFingerprint": f"fixture-{profile}", "admission": {"requestedModel": requested_model},
                    "models": [{"id": requested_model, "inputModalities": ["text", "image", "audio"]}]}

        def route(self):
            return {**ROUTE, "credentialProfileId": self.profile,
                    "accountFingerprint": f"fixture-{self.profile}"} if self.profile else ROUTE

        def upload_model_request(self, payload, *, idempotency_key, **_prepared):
            request = json.loads(payload)
            if mode.startswith("audio_"):
                self.profile = request["account"].get("profileId") or ROUTE["credentialProfileId"]
            event("upload", key=idempotency_key, payload=request)
            if mode == "lost_capture":
                raise ClaudexorUnavailable("daemon_unreachable", "controlled upload failure")
            return REF

        def create_model_operation(self, ref, *, timeout_sec=None, idempotency_key):
            event("create", key=idempotency_key)
            if not self.operation:
                self.operation = "operation-exact"
                event("generation", operation_id=self.operation)
            if mode == "lose_create" and not self.lost:
                self.lost = True
                raise ClaudexorUnavailable("daemon_unreachable", "controlled lost create reply")
            return self.detail()

        def lookup_model_operation(self, ref, *, idempotency_key, **kwargs):
            assert self.operation
            event("lookup", key=idempotency_key)
            return self.detail()

        def detail(self):
            pending = mode in {"pending", "cancel", "cancel_contended", "cancel_unreadable"} or mode == "slow" and self.polls < 8
            not_started = mode in {"quota", "auth", "mixed", "audio_quota"}
            refused = not_started or mode == "field"
            problem = {"code": {"quota": "subscription_window_exhausted", "audio_quota": "subscription_window_exhausted",
                                "auth": "auth_required",
                                "mixed": "credential_pool_exhausted", "field": "invalid_request"}.get(mode, "fixture_error"),
                       "message": "controlled refusal", "context": {"resetsAt": "2099-01-01T00:00:00Z"}}
            if mode == "field":
                problem["context"].update(httpStatus=400, vendorCode="string_above_max_length",
                                          parameter="instructions", providerMessage="private provider body")
            return {"id": self.operation, "state": "running" if pending else "failed" if refused else "succeeded",
                    "dispatch": {"state": "started" if pending else "not_started" if not_started else "response_received",
                                 "route": self.route()},
                    "response": {"state": "absent"} if pending else {"state": "ready", "ref": REF},
                    "problem": problem if refused else None}

        def get_model_operation(self, operation_id, **kwargs):
            assert operation_id == self.operation
            self.polls += 1
            event("poll", operation_id=operation_id)
            return self.detail()

        def get_model_result(self, operation_id, **kwargs):
            detail = self.detail()
            value = {"outcome": "failed" if detail["problem"] else "completed", "route": self.route(),
                     "message": {"role": "assistant", "content": "pixels read exactly once 🐍"},
                     "usage": {"input_tokens": 21, "output_tokens": 5},
                     "cost": {"knowledge": "unknown", "cashUsd": None}, "problem": detail["problem"]}
            return json.dumps(value).encode("utf-8")

        def acknowledge_model_result(self, operation_id, sha256, *, timeout_sec=None):
            event("ack", operation_id=operation_id)
            return {"id": operation_id, "response": {"state": "acknowledged", "ref": REF}}

        def cancel_model_operation(self, operation_id, **kwargs):
            event("cancel", operation_id=operation_id)
            return self.detail()

        def close(self):
            event("close")

    gateway = Gateway()

    def started(**_kw):
        if mode == "audio_asleep":  # this computer's engine recovers and admits nothing yet
            event("asked")
            time.sleep(0.05)
            raise ClaudexorUnavailable("daemon_recovery_only", "still recovering", status_code=503)
        return gateway

    transport.ensure_owned_gateway = started
    llm_capability_policy.read_owned_gateway = lambda **_kw: gateway  # model-input metadata, still no live service
    transport.config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC = 0.01
    pricing._fetch_live_rows = lambda *_: pytest.fail("VLM fixture must never fetch live pricing")
    original_write = vision_process._private_json

    def record_receipt(path, value):
        original_write(path, value)
        if path.name == "receipt.json":
            event("custody", fields=sorted(value["custody"]), operation_id=value["custody"]["operation_id"])

    vision_process._private_json = record_receipt
    if mode == "lost_capture":
        vision_process._capture_row = lambda _capture: None
    if mode in {"cancel_contended", "cancel_unreadable"}:
        real_read, refusals = Path.read_text, []

        def contended_read(self, *args, **kwargs):
            # Simulate a transient sharing refusal over intact published JSON.
            # The retained Windows failure did not identify its actual exception;
            # a refusal that never clears must still remain unreadable.
            if self.name == "control.json" and self.exists() and (mode == "cancel_unreadable" or not refusals):
                refusals.append(self)
                raise PermissionError(13, "controlled sharing violation", str(self))
            return real_read(self, *args, **kwargs)

        Path.read_text = contended_read
    if mode in {"checkpoint_fail", "checkpoint_retry"}:
        original = vision_process._private_json
        refused_once = False

        def fail_receipt(path, value):
            nonlocal refused_once
            if path.name == "receipt.json" and (mode == "checkpoint_fail"
                    or not refused_once and value["custody"]["operation_id"]):
                refused_once = True
                raise OSError("controlled IPC write failure")
            return original(path, value)

        vision_process._private_json = fail_receipt


@pytest.fixture
def child_fixture(tmp_path, monkeypatch):
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import shell

    events = tmp_path / "events.jsonl"
    original = shell._tracked_subprocess_run
    state = {"mode": "success", "paths": [], "timeouts": []}
    # The registry is the worker's: an earlier test of the same worker may have left its own entries there.
    earlier = set(shell._active_subprocesses)

    def run(argv, **kwargs):
        payload = Path(argv[-1])
        state["paths"].append(payload.parent)
        state["timeouts"].append(kwargs["timeout"])
        if os.name != "nt":
            assert payload.stat().st_mode & 0o777 == 0o600
            assert payload.parent.stat().st_mode & 0o777 == 0o700
        child_argv = list(argv)
        if state["mode"] == "launch_fast":
            from inspect import getsource

            bootstrap = getsource(_install_fast_wire) + f"\n_install_fast_wire({str(events)!r})\n"
        else:
            bootstrap = (f"import runpy; runpy.run_path({__file__!r})['_install_child_fixture']"
                         f"({state['mode']!r}, {str(events)!r}); ")
        child_argv[2] = bootstrap + argv[2]
        try:
            if state.get("window_from_checkpoint"):
                with monkeypatch.context() as patch:
                    patch.setattr(subprocess.Popen, "communicate", _window_from_checkpoint(events))
                    return original(child_argv, **kwargs)
            return original(child_argv, **kwargs)
        finally:
            for path in payload.parent.iterdir():
                if os.name != "nt":
                    assert path.stat().st_mode & 0o777 == 0o600

    monkeypatch.setattr(shell, "_tracked_subprocess_run", run)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "data" / "settings.json"))
    monkeypatch.setattr(vision_process.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.01)
    write_task_result(tmp_path / "data", "image-task", "running", root_task_id="image-task")
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path / "data", task_id="image-task", root_task_id="image-task")):
        yield state, events, tmp_path / "data"
    assert all(not path.exists() for path in state["paths"])
    assert not set(shell._active_subprocesses) - earlier  # the vision run tracks no subprocess past its end


def _events(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _checkpointed(events):
    """Whether the child has published its exact operation checkpoint (a complete custody row naming it)."""
    try:
        lines = events.read_text(encoding="utf-8").splitlines(keepends=True)
    except FileNotFoundError:
        return False
    for line in lines:
        if line.endswith("\n"):
            row = json.loads(line)
            if row["kind"] == "custody" and row["operation_id"]:
                return True
    return False


def _window_from_checkpoint(events, ceiling_sec=120):
    """Observe communicate without replacing the contained birth: its execution window opens only once the child
    has published its operation checkpoint. A loaded runner can spend any fixed window on the child's imports
    before it creates the operation (#2113); the expiry, the kill and the parent's read stay the real ones."""

    communicate = subprocess.Popen.communicate

    def wait_from_checkpoint(self, input=None, timeout=None):
        if isinstance(self.args, list) and any("_install_child_fixture" in str(arg) for arg in self.args):
            ceiling = time.monotonic() + ceiling_sec  # a bound for a child that never gets there, not a window
            while self.poll() is None and not _checkpointed(events) and time.monotonic() < ceiling:
                time.sleep(0.02)
        return communicate(self, input, timeout)

    return wait_from_checkpoint


def _call(client=None, *, timeout=1.0, **kwargs):
    return vision._vision_query_with_timeout(client, prompt="Describe only this image",
                                             images=[{"url": "data:image/png;base64,AAAA"}],
                                             model=MODEL, timeout=timeout, **kwargs)


def test_private_ipc_publication_never_exposes_an_empty_control_file(tmp_path, monkeypatch):
    actual_write = vision_process.atomic_write_json
    previous = []

    def observe(path, value):
        # This is the moment the concurrent child could read control. An empty
        # pre-created destination is invalid JSON and falsely cancels the call.
        previous.append(json.loads(path.read_text()) if path.exists() else None)
        actual_write(path, value)

    monkeypatch.setattr(vision_process, "atomic_write_json", observe)
    path = tmp_path / "control.json"
    first = {"receipt_id": "first", "reason": "cancelled"}
    second = {"receipt_id": "second", "reason": "deadline"}
    vision_process._private_json(path, first)
    vision_process._private_json(path, second)
    assert previous == [None, first]
    assert json.loads(path.read_text()) == second
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("mode", ["success", "slow", "lose_create", "checkpoint_fail", "checkpoint_retry"])
def test_real_child_retains_one_generation_and_unknown_cost(child_fixture, mode):
    state, events, root = child_fixture
    state["mode"] = mode
    # Lost-create recovery must survive ordinary cold imports on its first
    # control outage. The other cases keep 20ms to prove that transport bounds
    # do not become logical inference deadlines.
    text, usage = _call(timeout=1.0 if mode == "lose_create" else 0.02)
    assert text == "pixels read exactly once 🐍"
    assert usage["cost"] is None and usage["cost_final"] is False
    assert len(usage["ledger_attempt_ids"]) == 1
    assert ua.last_physical_attempt_capture().state == "settled"
    rows = _events(events)
    assert len([row for row in rows if row["kind"] == "generation"]) == 1
    assert len({row["key"] for row in rows if row["kind"] == "create"}) == 1
    assert any(row["kind"] == "ack" for row in rows)
    custody = [row for row in rows if row["kind"] == "custody"]
    if mode != "checkpoint_fail":
        assert [row["operation_id"] for row in custody] == ["", "operation-exact"]
        assert all(row["fields"] == ["invocation_id", "operation_id", "request_manifest_ref", "request_ref"] for row in custody)
    if mode == "slow":
        assert len([row for row in rows if row["kind"] == "poll"]) >= 8
        # No task clock: the child has no timeout at all (retired pin: > 90, the 6 h window),
        # and the 20 ms transport bound never becomes its inference deadline.
        assert state["timeouts"][0] is None
    request = next((root / "observability" / "calls" / "image-task").glob("*_model_request.json"))
    assert json.loads(request.read_text())["operation_id"] == "operation-exact"


@pytest.mark.parametrize("mode,code", [("quota", "subscription_window_exhausted"), ("auth", "auth_required"),
                                       ("mixed", "credential_pool_exhausted")])
def test_real_child_preserves_typed_refusal_receipt(child_fixture, mode, code):
    state, _, _ = child_fixture
    state["mode"] = mode
    with pytest.raises(ClaudexorModelNotDispatched) as caught:
        _call()
    error = caught.value
    assert error.code == code and error.reset_at == "2099-01-01T00:00:00Z"
    assert error.operation_id == "operation-exact" and error.route == ROUTE
    assert error.model_role == "vision"
    assert error.physical_attempt_capture.state == "released"
    assert error.ledger_attempt_ids == [error.physical_attempt_capture.attempt_id]


def test_real_child_reconstructs_provider_field_display_after_settlement(child_fixture):
    state, events, root = child_fixture
    state["mode"] = "field"
    with pytest.raises(ClaudexorModelError) as caught:
        _call()
    error = caught.value
    assert type(error) is ClaudexorModelError
    assert error.code == "invalid_request" and error.status_code == 400 and error.retryable is False
    assert error.operation_id == "operation-exact" and error.route == ROUTE and error.model_role == "vision"
    assert error.body == error.problem and error.problem["context"]["providerMessage"] == "private provider body"
    assert "provider_error_type=string_above_max_length, parameter=instructions" in error.display_message[:220]
    assert "private provider body" not in error.display_message
    assert str(error) == "invalid_request: controlled refusal"
    assert error.physical_attempt_capture.state == "settled"
    assert error.ledger_attempt_ids == [error.physical_attempt_capture.attempt_id]
    rows = _events(events)
    assert sum(row["kind"] == "generation" for row in rows) == sum(row["kind"] == "ack" for row in rows) == 1
    attempts = ledger_rows(root)
    assert [row["state"] for row in attempts] == ["settled"]


def test_finalization_cause_belongs_to_the_interrupted_wait(tmp_path):
    from ouroboros.model_wait import ModelWaitInterrupted, task_model_wait_scope

    reservation = SimpleNamespace(scope=ua.UsageScope(task_id="image-task"))
    error = ModelWaitInterrupted("finalize_requested")
    with task_model_wait_scope(task={"id": "image-task"}, drive_root=tmp_path,
                               event_queue=None, worker_slot_held=False) as frame:
        assert ua._interrupted_wait(reservation, error) is None
        frame.control_cause = "deadline"
        assert ua._interrupted_wait(reservation, error) == "host_timeout"
        assert ua._interrupted_wait(SimpleNamespace(scope=ua.UsageScope(task_id="other")), error) is None
        error.control_cause = "owner_requested_finalization"
        assert ua._interrupted_wait(reservation, error) == "cancelled"


def _parent_cancel(child_fixture, mode, reason):
    state, events, _ = child_fixture
    state["mode"] = mode

    def cancel_after_started():
        return "cancelled" if any(row["kind"] == "poll" for row in _events(events)) else None

    with pytest.raises(ClaudexorModelError) as caught:
        _call(model_poll_control=cancel_after_started)
    assert caught.value.control_reason == reason
    assert caught.value.operation_id == "operation-exact"
    assert caught.value.physical_attempt_capture.state == "unresolved"
    rows = _events(events)
    assert len([row for row in rows if row["kind"] == "generation"]) == 1
    assert {row["operation_id"] for row in rows if row["kind"] == "cancel"} == {"operation-exact"}
    # No task clock bounds this subscription call: the child ran without a timeout and
    # Stop still ended it, through its control watcher (1A: never an uninterruptible wait).
    assert state["timeouts"] == [None]


def test_parent_cancel_reaches_same_live_operation(child_fixture):
    _parent_cancel(child_fixture, "cancel", "cancelled")


@pytest.mark.parametrize("mode,reason", [("cancel_contended", "cancelled"),
                                         ("cancel_unreadable", "child_control_unreadable")])
def test_only_a_transient_control_read_refusal_still_reaches_the_cancel(child_fixture, mode, reason):
    _parent_cancel(child_fixture, mode, reason)


def test_dead_child_without_checkpoint_is_unknown_not_free(monkeypatch):
    from ouroboros.tools import shell

    monkeypatch.setattr(shell, "_tracked_subprocess_run", lambda *a, **k: SimpleNamespace(stdout="", stderr="", returncode=137))
    with pytest.raises(ClaudexorModelError) as caught:
        _call()
    error = caught.value
    assert error.code == "model_outcome_unknown" and error.operation_id == "" and error.route == {}
    assert not isinstance(error, ClaudexorModelNotDispatched)
    assert not hasattr(error, "physical_attempt_capture")


def test_killed_child_retains_exact_operation_checkpoint(child_fixture):
    state, events, root = child_fixture
    state["mode"] = "pending"
    state["window_from_checkpoint"] = True  # the window expires half a second after the operation exists
    with pytest.raises(ClaudexorModelError) as caught:
        vision_process.run_vision_child(child_timeout=0.5, subscription=True, model_role="vision",
                                        model=MODEL, prompt="one image", images=[], timeout=0.02)
    error = caught.value
    assert error.code == "model_outcome_unknown" and error.operation_id == "operation-exact"
    assert error.physical_attempt_capture.state == "dispatched"
    custody = error.model_operation_custody
    assert custody["invocation_id"] == error.physical_attempt_capture.attempt_id
    assert custody["request_ref"] == REF
    manifest = json.loads(Path(custody["request_manifest_ref"]["path"]).read_text())
    assert manifest["operation_id"] == error.operation_id
    assert len([row for row in _events(events) if row["kind"] == "generation"]) == 1
    rows = ledger_rows(root)
    assert rows[-1]["attempt_id"] == custody["invocation_id"]
    assert rows[-1]["state"] == "dispatched" and not any(row["state"] == "released" for row in rows)


@pytest.mark.parametrize("reserve,bound", [(0, False), (65536, True)])
def test_strict_child_schema_rejects_false_capture_and_wrong_receipt(reserve, bound):
    stored = {field.name for field in fields(ua.PhysicalAttemptCapture)}
    assert set(vision_process._CAPTURE["properties"]) == stored | {"connection_revision"}
    assert set(vision_process._CONTEXT["properties"]) == {field.name for field in fields(ua.PhysicalAttemptContext)}
    capture = asdict(ua.PhysicalAttemptCapture("a", MODEL, "claudexor", "released", "opaque"))
    capture["physical_context"] = asdict(ua.PhysicalAttemptContext(
        "owner_low", "low", "cold_estimate", "route", "round", None, None, False, False,
        view_kind="focus", response_reserve_tokens=reserve, window_witness_bound=bound))
    receipt = {"receipt_id": "ours", "custody": None, "capture": capture}
    capture.pop("candidate_image_digests")  # workers predating native source-image attribution
    vision_process._read_receipt(receipt, "ours")
    assert vision_process._restore_capture(capture).candidate_image_digests is None
    capture["candidate_image_digests"] = ["b" * 64]
    vision_process._read_receipt(receipt, "ours")
    assert vision_process._restore_capture(capture).candidate_image_digests == ("b" * 64,)
    assert capture["physical_context"].pop("requested_load_window") is None
    vision_process._read_receipt(receipt, "ours")
    assert vision_process._restore_capture(capture).physical_context.requested_load_window is None
    capture["physical_context"]["requested_load_window"] = 0 if not bound else 80000
    vision_process._read_receipt(receipt, "ours")
    restored = vision_process._restore_capture(capture).physical_context
    assert restored.requested_load_window == (80000 if bound else 0)
    assert restored.view_kind == "focus"
    assert restored.response_reserve_tokens == reserve and restored.window_witness_bound is bound
    for key, invalid in (("response_reserve_tokens", -1), ("response_reserve_tokens", "8192"),
                         ("response_reserve_tokens", True), ("window_witness_bound", "true"),
                         ("requested_load_window", -1), ("requested_load_window", True)):
        saved = capture["physical_context"][key]
        capture["physical_context"][key] = invalid
        with pytest.raises(Exception):
            vision_process._read_receipt(receipt, "ours")
        capture["physical_context"][key] = saved
    capture["physical_context"]["view_kind"] = ["focus"]
    with pytest.raises(Exception):
        vision_process._read_receipt(receipt, "ours")
    capture["physical_context"]["view_kind"] = "focus"
    with pytest.raises(ValueError, match="another invocation"):
        vision_process._read_receipt(receipt, "theirs")
    capture["effort"] = ["not", "an", "evidence", "object"]
    with pytest.raises(Exception):
        vision_process._read_receipt(receipt, "ours")
    capture["effort"] = None
    capture["state"] = "free"
    with pytest.raises(Exception):
        vision_process._read_receipt(receipt, "ours")


def test_vision_refusal_carries_the_revision_to_the_wait_only():
    from ouroboros.model_slots import WaitTier

    model, revision = "openai::vision", "api:openai#" + "a" * 32
    attempt = ua.PhysicalAttemptCapture("a", model, "openai", "released", "opaque", connection_revision=revision)
    capture = vision_process._capture_row(attempt)
    receipt = {"receipt_id": "ours", "custody": None, "capture": capture}
    restored = vision_process._restore_capture(vision_process._read_receipt(receipt, "ours")["capture"])
    wait = WaitTier(dict(model=model, processing_preference="fast", processing_connection=None))
    assert wait.refused(SimpleNamespace(physical_attempt_capture=restored)).revision == revision
    assert "connection_revision" not in asdict(restored)
    capture["connection_revision"] = None
    with pytest.raises(ValidationError):
        vision_process._read_receipt(receipt, "ours")


@pytest.mark.parametrize("terminal", [False, True], ids=["progress", "terminal"])
def test_strict_child_receipt_preserves_the_optional_api_surface(terminal):
    capture = asdict(ua.PhysicalAttemptCapture(
        "a", MODEL, "claudexor", "settled" if terminal else "dispatched", "opaque", api_surface="responses"))
    receipt = {"receipt_id": "ours", "custody": None, "capture": capture}
    if terminal:
        receipt.update(kind="success", text="pixels", usage={}, ledger_attempt_ids=["a"], error="", problem={},
                       operation_id="", model_role="vision", route={}, unknown=False, control_reason="", model_result=None)

    def restore():
        value = vision_process._read_receipt(receipt, "ours", terminal=terminal)
        return vision_process._restore_capture(value["capture"])

    assert restore().api_surface == "responses"
    capture["api_surface"] = ""
    assert restore().api_surface == ""
    del capture["api_surface"]
    assert restore().api_surface == ""
    capture["api_surface"] = None
    with pytest.raises(ValidationError):
        restore()
    capture["api_surface"] = "responses"
    capture["other_field"] = "unrecognized"
    with pytest.raises(ValidationError):
        restore()
    del capture["other_field"]
    with pytest.raises(ValueError, match="another invocation"):
        vision_process._read_receipt(receipt, "theirs", terminal=terminal)


def _child_here(argv, **_kwargs):
    """The tracked child's entry run in this process, in a context holding none of the parent's, as a new process does:
    what the child notes about the images it sent stays in its own memory."""
    import contextlib
    import contextvars
    import io
    from unittest import mock

    from ouroboros import vision_routing

    out = io.StringIO()
    with contextlib.redirect_stdout(out), mock.patch.dict(vision_routing._CANDIDATE_IMAGES, clear=True):
        contextvars.Context().run(vision_process.child_main, argv[-1])
    return SimpleNamespace(stdout=out.getvalue(), stderr="", returncode=0)


@pytest.mark.parametrize("rotate", [False, True])
def test_vision_child_checks_the_parents_fast_binding_at_dispatch(monkeypatch, settings_install, rotate):
    from ouroboros.llm import LLMClient
    from ouroboros.provider_connections import processing_account
    from ouroboros.tools import shell
    from tests._task_settings_helpers import save_role_choices

    model = "openai::vision"
    settings_install.write_text(json.dumps({
        "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL_VISION": model,
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"vision": "fast"}}))
    original = save_role_choices({"vision": (model, False)})["vision"][-1]
    sent = []

    def child(argv, **_kwargs):
        if rotate:
            save_role_choices({}, OPENAI_API_KEY="replacement")
        return _child_here(argv)

    def remote(_client, target, *_args, **_kwargs):
        sent.append((processing_account(target), target["processing_preference"]))
        return {"content": "ok"}, {}

    monkeypatch.setattr(shell, "_tracked_subprocess_run", child)
    monkeypatch.setattr(LLMClient, "_chat_remote", remote)
    vision._vision_query_with_timeout(LLMClient(), model=model, prompt="Describe", images=[])
    [(account, tier)] = sent
    assert (account != original) is rotate
    assert tier == ("" if rotate else "fast")


@pytest.mark.parametrize("rewrite", [False, True])
def test_real_vision_child_checks_launch_fast_on_the_exact_document(child_fixture, monkeypatch, rewrite):
    _check_real_vision_fast(child_fixture, monkeypatch, rotate=False, rewrite=rewrite)


def test_real_vision_child_uses_reconfirmed_fast_after_key_rotation(child_fixture, monkeypatch):
    _check_real_vision_fast(child_fixture, monkeypatch, rotate=True, rewrite=False)


def _check_real_vision_fast(child_fixture, monkeypatch, *, rotate, rewrite):
    from ouroboros import config, subagent_runtime
    from ouroboros.llm import LLMClient
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.provider_connections import live_connection_account, processing_revision, settings_snapshot
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV
    from ouroboros.tools import shell
    from tests._task_settings_helpers import save_role_choices
    from tests._vision_media_fixtures import PNG

    state, events, data = child_fixture
    state["mode"] = "launch_fast"
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "SETTINGS_PATH", data / "settings.json")
    for key in ("OPENAI_API_KEY", "OPENAI_API_SURFACE", "OPENAI_BASE_URL", "OUROBOROS_CONNECTIONS",
                "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS",
                PROJECTED_SETTINGS_ENV, PROJECTED_PROPOSALS_ENV, config.SETTINGS_INTEGRITY_ENV):
        monkeypatch.delenv(key, raising=False)
    model, session = "openai::vision", current_custody_session_id()
    config.SETTINGS_PATH.write_text(json.dumps({
        "OUROBOROS_MODEL_VISION": model, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"vision": "fast"}}))

    def document_revision():
        return f"proc:{session[:12]}:openai:document:" + ":".join(map(str, settings_snapshot()[1:]))

    choice = {"vision": (model, False)}
    if rotate:
        old = save_role_choices(choice, OPENAI_API_KEY="synthetic-old")["vision"][-1]
        task = subagent_runtime.apply_task_start_settings()
        assert task.environ["OPENAI_API_KEY"] == "synthetic-old"
        expected_key = "synthetic-new"
        parent_revision = save_role_choices(choice, OPENAI_API_KEY=expected_key)["vision"][-1]
        assert parent_revision.startswith("api:openai#") and parent_revision != old
    else:
        task = None
        expected_key = "synthetic-launch"
        monkeypatch.setenv("OPENAI_API_KEY", expected_key)
        proof = save_role_choices(choice)["vision"]
        assert proof[-1] == processing_revision(f"proc:{session[:12]}:openai:env")
        parent_revision = processing_revision(document_revision())
    tracked = shell._tracked_subprocess_run

    def launch(argv, **kwargs):
        raw = Path(argv[-1]).read_bytes()
        for secret in (expected_key, "synthetic-old"):
            assert secret.encode() not in raw and secret not in str(argv)
        payload = json.loads(raw)
        assert payload["processing_preference"] == "fast"
        assert payload["processing_connection"] == [parent_revision, ""]
        if rewrite:  # Same payer and settings, different document after the parent captured its choice.
            config.SETTINGS_PATH.write_bytes(config.SETTINGS_PATH.read_bytes() + b" ")
        assert kwargs["env"]["OPENAI_API_KEY"] == expected_key
        keep = ("PATH", "SYSTEMROOT", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX",
                "OUROBOROS_DATA_DIR", "OUROBOROS_SETTINGS_PATH",
                "OPENAI_API_KEY", "TOTAL_BUDGET", PROJECTED_SETTINGS_ENV, PROJECTED_PROPOSALS_ENV)
        kwargs["env"] = {k: v for k, v in kwargs["env"].items() if k in keep or k.startswith("OURO_PROC_CONTAINER_")}
        return tracked(argv, **kwargs)

    monkeypatch.setattr(shell, "_tracked_subprocess_run", launch)
    with config.task_settings_scope(task):
        text, _ = vision._vision_query_with_timeout(LLMClient(), model=model, prompt="Describe",
                                                    images=[vision._image_payload_from_bytes(PNG, "image/png")], timeout=60)
    [send] = _events(events)
    assert state["timeouts"] == [60 + config.NESTED_SETTLEMENT_MARGIN_SEC]
    assert text == "ok" and send["pid"] != os.getpid() and send["session"] == session
    assert send["tier"] == ("absent" if rewrite else "priority")
    capture = ua.last_physical_attempt_capture()
    assert (capture.provider, capture.model) == ("openai", "openai/vision")
    assert capture.submitted_processing_mode == ("" if rewrite else "priority")
    assert capture.connection_revision == (live_connection_account(model) if rotate else document_revision())
    assert (processing_revision(capture.connection_revision) == parent_revision) is not rewrite


def test_vision_child_keeps_the_recipient_when_following_remote_main(monkeypatch, settings_install):
    from ouroboros.llm import LLMClient
    from ouroboros.tools import shell
    from tests._task_settings_helpers import save_role_choices

    model, digest = "claudexor@lab::codex=reader", "a" * 64
    settings_install.write_text(json.dumps({"OUROBOROS_MODEL": model, "OUROBOROS_MODEL_VISION": "",
                                            "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"}}))
    monkeypatch.setattr("ouroboros.remote_placement.processing_recipient", lambda *_: digest)
    save_role_choices({"main": (model, False)})
    monkeypatch.setattr(shell, "_tracked_subprocess_run", _child_here)
    monkeypatch.setattr(LLMClient, "_resolve_remote_target", lambda *_: {
        "provider": "claudexor", "connection": "lab", "source": "codex", "resolved_model": "reader"})
    seen = []
    monkeypatch.setattr(LLMClient, "_chat_remote", lambda _, target, *args, **kw:
                        (seen.append(target) or {"content": "ok"}, {}))
    vision._vision_query_with_timeout(LLMClient(), model=model, prompt="Describe", images=[])
    [target] = seen
    assert (target["processing_preference"], target["_processing_recipient"]) == ("fast", digest)


@pytest.mark.parametrize("rank", ["owner action", "owner's turn", "background", "none written"])
def test_the_childs_model_call_queues_with_its_parents_rank(tmp_path, monkeypatch, rank):
    """The image call runs in a child Python, which holds none of its parent's turn: on a local engine busy with
    background work a call or a Main turn reading an image would wait behind it (Astra, hf-fu1b). The parent writes its
    own rank (``model_concurrency.owner_awaits``) into the payload, true for an action of the owner's or a turn they
    await and false for background work, and the child makes its model call under it (``owner_action_calls``). A
    payload with none written queues as background."""
    import contextlib
    import inspect

    from ouroboros import model_concurrency as mc
    from ouroboros.llm import LLMClient
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools import shell

    payloads, seen, signature = [], [], inspect.signature(LLMClient.vision_query)

    def vision_query(self, **kwargs):  # the child's model call, as the real one takes its arguments: its rank there
        signature.bind(self, **kwargs)
        seen.append(mc._owner_awaits())
        return "one pixel", {}

    def child(argv, **_kwargs):
        payload = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        payloads.append(dict(payload))
        if rank == "none written":
            payload.pop("_owner_awaits")
            Path(argv[-1]).write_text(json.dumps(payload), encoding="utf-8")
        return _child_here(argv)

    monkeypatch.setattr(LLMClient, "vision_query", vision_query)
    monkeypatch.setattr(shell, "_tracked_subprocess_run", child)
    ref = {"chat_id": 1, "client_message_id": "c1", "ts": "2026-12-09T00:00:00+00:00"}
    turn = {"id": "image-task", "_is_direct_chat": True, "metadata": {"origin_message_ref": ref}}
    with (mc.owner_action_calls() if rank in ("owner action", "none written") else
          task_model_wait_scope(task=turn, drive_root=tmp_path, event_queue=None, worker_slot_held=False)
          if rank == "owner's turn" else contextlib.nullcontext()):
        assert mc._owner_awaits() is (rank != "background")  # the parent's own rank
        text, _usage = vision_process.run_vision_child(child_timeout=30, subscription=False, model=MODEL,
                                                       prompt="one image", images=[])
    assert text == "one pixel"
    assert payloads[0]["_owner_awaits"] is (rank != "background")  # the parent's side of the boundary
    assert seen == [rank in ("owner action", "owner's turn")]  # the child's


@pytest.mark.parametrize("carries,remembered", [("image", True), ("image and file", False)])
def test_a_refused_call_says_across_the_child_whether_a_file_rode_with_its_images(chat, monkeypatch, carries, remembered):
    """The provider's 400 reaches the parent with what the child's own call counted in its request. A picture alone is
    not given to the route again in this task. Beside an original the refusal may
    be about that one, so a later image-only call is not refused for it."""
    import base64

    import httpx

    from ouroboros.media_wire import media_part
    from ouroboros.tools import shell
    from ouroboros.tools.vision_media import pin_required_original
    from ouroboros.vision_routing import REFUSED_IMAGES_KEY, query_image_digests
    from tests._vision_media_fixtures import GEMINI, PDF, PNG

    picture = {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}
    file = media_part(PDF, "application/pdf", "file", "scan.pdf")
    images, media = [picture], [file] if carries == "image and file" else []
    _keepalive_wire(monkeypatch, lambda _request: httpx.Response(
        400, json={"error": {"message": "Cannot read this content", "code": "bad_part"}}))
    monkeypatch.setattr(shell, "_tracked_subprocess_run", _child_here)
    ctx = SimpleNamespace(_accumulated_usage={})
    with pytest.raises(RuntimeError, match="Cannot read this content") as refused:
        vision_process.run_vision_child(child_timeout=30, subscription=False, model=GEMINI, prompt="What?", images=images,
                                        media=[pin_required_original(part, GEMINI) for part in media])
    said = vision._vlm_failure(ctx, "VLM failed", refused.value, GEMINI, images)
    assert "Cannot read this content" in said
    known = ctx._accumulated_usage.get(REFUSED_IMAGES_KEY) or {}
    assert [list(digests) for digests in known.values()] == ([query_image_digests([picture])] if remembered else [])


def test_only_unsettled_image_call_retries_under_parent_wait(child_fixture, monkeypatch):
    from ouroboros.model_wait import task_model_wait_scope

    state, events, root = child_fixture
    state["mode"] = "quota"
    client = SimpleNamespace()
    waits = []
    with task_model_wait_scope(task={"id": "image-task"}, drive_root=root,
                               event_queue=None, worker_slot_held=True) as wait:
        def resume(actual_client, error, kwargs):
            assert actual_client is client and error.code == "subscription_window_exhausted"
            waits.append(error)
            state["mode"] = "success"
            return {**kwargs, "model_account_override": "replacement"}

        monkeypatch.setattr(wait, "wait", resume)
        text, usage = _call(client)
    assert text == "pixels read exactly once 🐍" and len(waits) == 1
    assert len(usage["ledger_attempt_ids"]) == 2
    uploads = [row["payload"] for row in _events(events) if row["kind"] == "upload"]
    assert len(uploads) == 2 and uploads[0]["messages"] == uploads[1]["messages"]
    assert uploads[1]["account"] == {"mode": "pin", "profileId": "replacement"}
    assert len(state["paths"]) == 2  # No tool/image-preparation replay; only the unsettled LLM call.


def _held_wav():
    from ouroboros.tools.vision_media import media_part, pin_required_original
    from tests._vision_media_fixtures import _wav

    return pin_required_original(media_part(_wav(), "audio/wav", "audio", "tone.wav"), MODEL, account="")


def test_older_engine_reports_an_unsent_wav_through_the_real_vision_child(child_fixture, monkeypatch, tmp_path):
    from tests._vision_media_fixtures import _wav

    state, events, root = child_fixture
    assert state["mode"] == "success"  # the legacy engine can answer text, but declares no inline inputs
    path = tmp_path / "tone.wav"
    path.write_bytes(_wav())
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    monkeypatch.setattr(vision, "_allowed_file_roots", lambda *_a, **_kw: [tmp_path])
    ctx = _vlm_ctx()
    ctx.drive_root = root
    result = vision._vlm_query(ctx, "When does the tone begin?", file_path=str(path))
    assert result.startswith("⚠️ VLM_NO_MEDIA_ROUTE: nothing was sent:")
    assert "does not declare inline model inputs" in result
    assert not any(row["kind"] in {"upload", "create", "generation"} for row in _events(events))
    assert len(state["paths"]) == 1 and ledger_rows(root) == []


@pytest.mark.parametrize("ends", ["Stop", "Stop between reads", "its window"])
def test_an_original_s_preflight_in_the_child_hears_its_own_end_and_says_nothing_was_sent(child_fixture, monkeypatch, ends):
    """The engine sleeps, or stalls between the two reads that prove the file, while the parent is told to stop or the
    window it selected ends: the child stops asking at once and its receipt states an unsent call without an attempt."""
    from ouroboros.model_wait import ModelWaitInterrupted, task_model_wait_scope

    state, events, root = child_fixture
    monkeypatch.setenv("OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC", "60")  # a child that hears nothing still ends here
    state["mode"] = "audio_stalls" if "reads" in ends else "audio_asleep"
    monkeypatch.setattr(vision, "NESTED_SETTLEMENT_MARGIN_SEC", 10)
    options = {"_deadline_ts": time.time() + 25} if ends == "its window" else {}  # less both settlement margins
    stop = lambda: "cancelled" if any(row["kind"] == "asked" for row in _events(events)) else ""  # noqa: E731
    with task_model_wait_scope(task={"id": "image-task"}, drive_root=root, event_queue=None, worker_slot_held=True,
                               owner_control=stop if ends != "its window" else lambda: ""):
        with pytest.raises((ModelWaitInterrupted, RuntimeError)) as ended:
            _call(media=[_held_wav()], model_account_override="", timeout=60.0, **options)
    rows = [row["kind"] for row in _events(events)]
    assert not {"upload", "create", "generation"} & set(rows) and ledger_rows(root) == []
    assert "daemon_model" not in rows, "the second read was asked after Stop"
    assert getattr(ended.value, "code", "") != "model_outcome_unknown" and len(state["paths"]) == 1
    if ends == "its window":
        assert not isinstance(ended.value, ModelWaitInterrupted) and "interrupted: deadline" in str(ended.value)
    else:
        assert ended.value.control_reason == "cancelled" and ended.value.previous_error.operation_id == ""


def test_an_engine_silent_for_the_child_s_whole_call_is_an_unsent_file_not_an_unknown_one(
        child_fixture, monkeypatch, tmp_path):
    from tests._vision_media_fixtures import _wav

    state, events, root = child_fixture
    monkeypatch.setenv("OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC", "60")  # the call's own shorter limit ends the wait
    state["mode"] = "audio_asleep"
    path = tmp_path / "tone.wav"
    path.write_bytes(_wav())
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    monkeypatch.setattr(vision, "_allowed_file_roots", lambda *_a, **_kw: [tmp_path])
    monkeypatch.setattr(vision, "main_transport_timeout_sec", lambda *_a, **_k: 0.2)
    ctx = _vlm_ctx()
    ctx.drive_root = root
    result = vision._vlm_query(ctx, "When does the tone begin?", file_path=str(path))
    assert result.startswith("⚠️ VLM_QUERY_FAILED:") and "daemon_recovery_only" in result, result
    assert "upload" not in [row["kind"] for row in _events(events)] and ledger_rows(root) == []


def test_a_child_that_lost_the_capture_of_an_admitted_attempt_still_names_it_and_stays_unknown(child_fixture):
    """The attempt was released here, but its receipt is gone: the id its reservation left keeps the parent from
    reading the empty capture as a call that never admitted one."""
    state, events, root = child_fixture
    state["mode"] = "lost_capture"
    with pytest.raises(ClaudexorModelError) as lost:
        _call(timeout=30.0)
    assert lost.value.code == "model_outcome_unknown" and not isinstance(lost.value, ClaudexorModelNotDispatched)
    assert [row["kind"] for row in _events(events)].count("upload") == 1 and len(ledger_rows(root)) == 1


@pytest.mark.parametrize("ends", ["its own time", "cancelled", "owner_pause"])
def test_a_helper_keeps_its_own_spent_time_and_passes_on_a_stop_or_a_pause(tmp_path, ends):
    """The time of one helper or tool, spent under a live wait owner, refuses its send and stays a failure the helper
    answers in its own way; only Stop and Pause leave it as the control of the whole work."""
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted, require_physical_dispatch_window
    from ouroboros.llm_claudexor import propagate_model_error
    from ouroboros.model_wait import ModelWaitInterrupted, execution_deadline_scope, monotonic_now, task_model_wait_scope

    own = ends == "its own time"
    with task_model_wait_scope(task={"id": "helper-task"}, drive_root=tmp_path, event_queue=None, worker_slot_held=True,
                               owner_control=lambda: "" if own else ends):
        with execution_deadline_scope(monotonic_now() + (-1 if own else 60)):
            with pytest.raises(PhysicalDispatchInterrupted) as refused:
                require_physical_dispatch_window()
    assert refused.value.control_reason == ("execution_deadline" if own else ends)
    if own:
        assert propagate_model_error(refused.value) is None
        return
    with pytest.raises(ModelWaitInterrupted) as control:
        propagate_model_error(refused.value)
    assert control.value.control_reason == ends


@pytest.mark.parametrize("contradiction", [
    None, {"ledger_attempt_ids": ["a"]}, {"operation_id": "operation-exact"}, {"unknown": True},
    {"custody": {"operation_id": "", "invocation_id": "a", "request_ref": {}, "request_manifest_ref": {}}},
], ids=["preflight", "admitted-attempt", "operation", "unknown", "custody"])
@pytest.mark.parametrize("kind", ["not_dispatched", "send_refused"])
def test_only_a_child_that_admitted_no_attempt_reports_unsent_without_its_receipt(kind, contradiction):
    """An absent capture alone proves nothing: with an attempt, an operation or its custody named beside it, the
    released receipt was lost, whether the engine or the call's own window ended the send."""
    terminal = {"receipt_id": "ours", "capture": None, "custody": None, "kind": kind, "text": "",
                "usage": {}, "ledger_attempt_ids": [], "error": "daemon_not_answering",
                "problem": {"code": "daemon_not_answering"}, "operation_id": "", "model_role": "vision", "route": {},
                "unknown": False, "control_reason": "deadline" if kind == "send_refused" else "", "model_result": None,
                **(contradiction or {})}
    if contradiction is None:
        with pytest.raises(ClaudexorModelNotDispatched if kind == "not_dispatched" else RuntimeError) as unsent:
            vision_process._decode_terminal(terminal, "ours")
        assert unsent.value.ledger_attempt_ids == []
        assert kind == "send_refused" or unsent.value.code == "daemon_not_answering"
        return
    with pytest.raises(ValueError, match="non-dispatch requires"):
        vision_process._read_receipt(terminal, "ours", terminal=True)


@pytest.mark.parametrize("switch", [True, False], ids=["owner-switch", "passive-drift"])
def test_original_rebinds_in_parent_only_for_an_accepted_wait_switch(child_fixture, monkeypatch, switch):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools.vision_media import MediaRecipientChanged
    from tests._vision_media_fixtures import _carried, _wav

    state, events, root = child_fixture
    state["mode"] = "audio_quota"
    held = _held_wav()
    with task_model_wait_scope(task={"id": "image-task"}, drive_root=root, event_queue=None,
                               worker_slot_held=True) as wait:
        def resumed(_client, error, values):
            assert error.code == "subscription_window_exhausted"
            state["mode"] = "audio_success"
            changed = {"model": MODEL, "use_local": False, "model_account_override": "replacement"}
            if switch:
                wait.overrides["vision"] = changed  # real wait controller replaces this entry only on accepted Switch
            return {**values, **changed}

        monkeypatch.setattr(wait, "wait", resumed)
        if switch:
            _, usage = _call(media=[held], model_account_override="")
            assert len(usage["ledger_attempt_ids"]) == 2 and usage["_vision_query_receipt"].get("recipient")
        else:
            with pytest.raises(MediaRecipientChanged, match="VLM_MEDIA_RECIPIENT_CHANGED"):
                _call(media=[held], model_account_override="")
    uploads = [row["payload"] for row in _events(events) if row["kind"] == "upload"]
    assert [item["account"] for item in uploads] == [{"mode": "auto"}] + (
        [{"mode": "pin", "profileId": "replacement"}] if switch else [])
    assert all(_carried(row["messages"][0]["content"][-1]) == _wav() for row in uploads)


@pytest.mark.parametrize("chosen, lane", [({"model": "gigachat::GigaChat-3-Ultra", "use_local": False}, "GigaChat"),
                                          ({"model": "llama", "use_local": True}, "local llama.cpp")])
def test_a_wait_switched_to_a_lane_of_ours_names_it_and_starts_no_child(child_fixture, monkeypatch, chosen, lane):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools.vision_media import MediaRecipientChanged

    state, events, root = child_fixture
    state["mode"] = "audio_quota"
    monkeypatch.setenv("GIGACHAT_USER", "person")  # a login and password: no key to compare
    monkeypatch.setenv("GIGACHAT_PASSWORD", "fixture-password")
    with task_model_wait_scope(task={"id": "image-task"}, drive_root=root, event_queue=None,
                               worker_slot_held=True) as wait:
        def resumed(_client, _error, values):
            wait.overrides["vision"] = changed = {**chosen, "model_account_override": ""}
            return {**values, **changed}

        monkeypatch.setattr(wait, "wait", resumed)
        with pytest.raises(MediaRecipientChanged, match=f"VLM_NO_MEDIA_ROUTE: our {lane} lane carries no"):
            _call(media=[_held_wav()], model_account_override="")
    assert len([row for row in _events(events) if row["kind"] == "upload"]) == 1 and len(state["paths"]) == 1


def test_tool_envelope_needs_no_prediction_of_the_route(monkeypatch):
    monkeypatch.setattr(vision, "_get_llm_client", lambda: pytest.fail("the wait needs no model lookup"))
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: 900)
    assert vision._vision_tool_timeout(None, {}) == 900 + 2 * vision.NESTED_SETTLEMENT_MARGIN_SEC
    # No task clock: no envelope at all (retired: the 6 h window); the child's watcher owns Stop.
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: None)
    assert vision._vision_tool_timeout(None, {}) is None
    assert vision._vision_tool_timeout(None, {"model": MODEL}) is None


def test_real_parent_quota_controller_polls_metadata_then_rejoins_image_call(child_fixture, monkeypatch):
    from ouroboros.model_wait import task_model_wait_scope

    state, events, root = child_fixture
    state["mode"] = "quota"
    catalog_calls = []

    def catalog(source, account, *, requested_model=None):
        catalog_calls.append((source, account))
        state["mode"] = "success"
        return {"source": source, "models": [{"id": "image-model"}]}

    client = SimpleNamespace(
        claudexor_model_sources=lambda: {"sources": [{"id": "fixture", "credentialHarness": "fixture"}]},
        claudexor_model_catalog=catalog,
    )
    resolutions, phases = [], []
    monkeypatch.setattr(vision, "_get_llm_client", lambda: client)
    monkeypatch.setattr(vision, "_resolve_vlm_model", lambda *_a, **_k: resolutions.append(MODEL) or MODEL)
    monkeypatch.setattr(vision, "emit_cognitive_operation_event", lambda *_a, **kw: phases.append(kw["phase"]))
    ctx = SimpleNamespace(task_metadata={}, deadline_ts=None, task_id="image-task", event_queue=None)
    with task_model_wait_scope(task={"id": "image-task"}, drive_root=root,
                               event_queue=None, worker_slot_held=True):
        text = vision._vlm_query(ctx, "Describe only this image", image_url="data:image/png;base64,AAAA")
    assert text == "pixels read exactly once 🐍" and catalog_calls == [("fixture", None)]
    assert resolutions == [MODEL] and phases == ["started", "finished"]
    assert len([row for row in _events(events) if row["kind"] == "upload"]) == 2
    persisted = read_result(root, "image-task")
    wait, = persisted["model_waits"].values()
    assert wait["state"] == "resolved" and wait["resolution"] == "resource_available"


def _vlm_ctx():
    from ouroboros.tools.registry import BrowserState

    state = BrowserState()
    state.last_screenshot_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    from ouroboros.tools.tool_result import _TOOL_RESULT_ATTR

    # The attribute the registry's result sidecar uses, so the typed result is observable.
    return SimpleNamespace(browser_state=state, event_queue=None, task_id="image-task", task_attempt=None,
                           _accumulated_usage={}, pending_events=[], **{_TOOL_RESULT_ATTR: None})


@pytest.mark.parametrize("tool,label", [("vlm_query", "VLM_QUERY_FAILED"), ("analyze_screenshot", "VLM_ANALYSIS_FAILED")])
def test_tool_result_carries_the_reconstructed_typed_provider_projection(child_fixture, monkeypatch, tool, label):
    """#763: the provider field the child's receipt carries reaches the tool's returned text."""
    from ouroboros.tools.tool_result import _published_tool_result

    state, _, _ = child_fixture
    state["mode"] = "field"
    monkeypatch.setattr(vision, "_get_llm_client", lambda: None)
    monkeypatch.setattr(vision, "_resolve_vlm_model", lambda *a, **k: MODEL)
    ctx = _vlm_ctx()
    text = (vision._vlm_query(ctx, prompt="Describe only this image", image_url="data:image/png;base64,AAAA")
            if tool == "vlm_query" else vision._analyze_screenshot(ctx, prompt="Describe only this image"))
    first = text.splitlines()[0]
    assert first.startswith(f"⚠️ {label}: ") and "provider_error_type=string_above_max_length" in first
    assert "parameter=instructions" in first and "invalid_request: controlled refusal" in first
    assert "private provider body" not in text  # the raw provider body never joins the projection
    published = _published_tool_result(ctx, None)
    assert published.text == text and published.code == "VLM_ERROR"
    # Machine metadata is unchanged; only the returned text gained the typed projection.
    assert dict(published.meta) == {"model": MODEL, "provider_status_code": 400}


@pytest.mark.parametrize("error,shown", [
    (RuntimeError("HTTP 400 image input is not supported"), "HTTP 400 image input is not supported"),
    (ClaudexorModelError({"code": "invalid_request", "message": "plain refusal"}), "invalid_request: plain refusal"),
])
def test_an_error_without_typed_fields_keeps_its_own_text(monkeypatch, error, shown):
    monkeypatch.setattr(vision, "_get_llm_client", lambda: None)
    monkeypatch.setattr(vision, "_resolve_vlm_model", lambda *a, **k: MODEL)
    monkeypatch.setattr(vision, "_vision_query_with_timeout", lambda *a, **k: (_ for _ in ()).throw(error))
    assert vision._vlm_query(_vlm_ctx(), prompt="p", image_url="data:image/png;base64,AAAA") == f"⚠️ VLM_QUERY_FAILED: {shown}"


def test_an_unknown_outcome_is_still_raised_not_turned_into_a_result(monkeypatch):
    unknown = ClaudexorModelError({"code": "provider_failed", "message": "lost",
                                   "context": {"vendorCode": "should_not_show"}}, unknown=True)
    monkeypatch.setattr(vision, "_get_llm_client", lambda: None)
    monkeypatch.setattr(vision, "_resolve_vlm_model", lambda *a, **k: MODEL)
    monkeypatch.setattr(vision, "_vision_query_with_timeout", lambda *a, **k: (_ for _ in ()).throw(unknown))
    with pytest.raises(ClaudexorModelError) as caught:
        vision._vlm_query(_vlm_ctx(), prompt="p", image_url="data:image/png;base64,AAAA")
    assert caught.value is unknown and "should_not_show" not in unknown.display_message


@pytest.mark.parametrize("contradiction", ["dispatch", "unbound_attempt", "other_receipt"])
def test_child_cannot_label_open_or_unmatched_custody_an_unsent_media_refusal(contradiction):
    from ouroboros.tools.vision_media import MediaRecipientChanged

    terminal = {"receipt_id": "ours", "capture": None, "custody": None, "kind": "media_refused", "text": "",
                "usage": {}, "ledger_attempt_ids": [], "error": "VLM_NO_MEDIA_ROUTE: nothing was sent",
                "problem": {}, "operation_id": "", "model_role": "vision", "route": {}, "unknown": False,
                "control_reason": "", "model_result": None}
    with pytest.raises(MediaRecipientChanged, match="VLM_NO_MEDIA_ROUTE"):
        vision_process._decode_terminal(terminal, "ours")
    if contradiction == "dispatch":
        terminal["capture"] = asdict(ua.PhysicalAttemptCapture("a", MODEL, "claudexor", "dispatched", "opaque"))
    elif contradiction == "unbound_attempt":
        terminal["ledger_attempt_ids"] = ["a"]
    else:
        terminal["receipt_id"] = "theirs"
    with pytest.raises(ValueError, match="cannot have dispatched|another invocation"):
        vision_process._read_receipt(terminal, "ours", terminal=True)


@pytest.mark.parametrize("tool", ["vlm_query", "analyze_screenshot"])
@pytest.mark.parametrize("case", ["explicit-matches-slot-retry", "explicit-differs-passive", "implicit-follows-passive", "explicit-owner-switch"])
def test_explicit_vision_image_model_is_never_silently_redirected_by_settings(tmp_path, monkeypatch, tool, case):
    """Explicitly named image models in vlm_query and analyze_screenshot keep their model across Settings Vision
    slot edits (both manual Retry when initially matching the slot and passive slot watches when differing), decoded
    through the real vision_process child terminal boundary; implicit Vision-slot calls follow Settings and explicit
    owner Switch moves the call."""
    import queue as q_mod
    from ouroboros import config, model_wait, route_choice as rc
    from ouroboros.gateway import task_model_wait as wait_gateway
    from ouroboros.task_results import write_task_result
    from supervisor import queue as task_queue

    explicit_model = "claudexor::fixture=explicit-vision-a"
    other_slot = "claudexor::fixture=other-vision-b"
    replacement = "claudexor::fixture=replacement-vision-c"
    initial_slot = other_slot if case == "explicit-differs-passive" else explicit_model
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("OUROBOROS_MODEL", initial_slot)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", initial_slot)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_VISION", raising=False)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.0)
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    write_task_result(tmp_path, "image-task", "running", root_task_id="image-task")
    task = {"id": "image-task", "_attempt": 1, "drive_root": str(tmp_path)}
    monkeypatch.setattr(task_queue, "RUNNING", {"image-task": {"task": task, "attempt": 1}})
    monkeypatch.setattr(task_queue, "DRIVE_ROOT", tmp_path)

    sent_models = []
    client = SimpleNamespace(
        claudexor_model_sources=lambda **_kw: {"sources": [{"id": "fixture", "credentialHarness": "fixture"}]},
        claudexor_model_catalog=lambda *_a, **_kw: {},
    )
    monkeypatch.setattr(vision, "_get_llm_client", lambda: client)

    def fake_child(**kwargs):
        sent_models.append(kwargs["model"])
        if len(sent_models) == 1:
            terminal = {
                "receipt_id": "vlm-r1", "kind": "model", "text": "", "usage": {}, "ledger_attempt_ids": ["att-1"],
                "error": "subscription_window_exhausted: controlled quota",
                "problem": {"code": "subscription_window_exhausted", "message": "controlled quota",
                            "context": {"resetsAt": "2099-01-01T00:00:00Z"}},
                "operation_id": "op-vlm-1", "model_role": "vision",
                "route": {"source": "fixture", "model": kwargs["model"].split("=", 1)[-1], "credentialProfileId": "acct-a"},
                "unknown": False, "control_reason": "", "model_result": None, "custody": None,
                "capture": asdict(ua.PhysicalAttemptCapture("att-1", kwargs["model"], "claudexor", "released", "opaque")),
            }
            vision_process._decode_terminal(terminal, "vlm-r1")
        return "verified pixels", {"prompt_tokens": 5, "completion_tokens": 2}

    monkeypatch.setattr(vision_process, "run_vision_child", fake_child)
    ctx = _vlm_ctx()
    events = q_mod.Queue()
    acted = []
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=events, worker_slot_held=True):
        real_watch = rc.wait_watch_change

        def drive_wait(w, state, **kw):
            if not acted:
                acted.append(1)
                monkeypatch.setenv("OUROBOROS_MODEL_VISION", replacement)
                if case == "explicit-matches-slot-retry":
                    wait = next(ev for ev in reversed(list(events.queue)) if ev.get("type") == "task_model_wait")
                    wait_gateway._decide(tmp_path, {"request_id": "retry-vlm",
                                                    "decision_id": f"model_wait:image-task:{wait['wait_id']}",
                                                    "revision": wait["revision"], "action": "retry"})
                elif case == "explicit-owner-switch":
                    wait = next(ev for ev in reversed(list(events.queue)) if ev.get("type") == "task_model_wait")
                    wait_gateway._decide(tmp_path, {"request_id": "switch-vlm",
                                                    "decision_id": f"model_wait:image-task:{wait['wait_id']}",
                                                    "revision": wait["revision"], "action": "switch",
                                                    "model": replacement, "credential_profile_id": "",
                                                    "use_local": False, "persist_role": False})
                return real_watch(w, state, **kw)
            if case == "explicit-differs-passive" and len(acted) == 1:
                acted.append(2)
                wait = next(ev for ev in reversed(list(events.queue)) if ev.get("type") == "task_model_wait")
                wait_gateway._decide(tmp_path, {"request_id": "retry-after-passive",
                                                "decision_id": f"model_wait:image-task:{wait['wait_id']}",
                                                "revision": wait["revision"], "action": "retry"})
            return real_watch(w, state, **kw)

        monkeypatch.setattr(rc, "wait_watch_change", drive_wait)
        named = "" if case == "implicit-follows-passive" else explicit_model
        if tool == "vlm_query":
            out = vision._vlm_query(ctx, prompt="Describe", image_url="data:image/png;base64,AAAA", model=named)
        else:
            out = vision._analyze_screenshot(ctx, prompt="Describe", model=named)
    assert "verified pixels" in out, (case, tool, out, sent_models)
    expected_second = replacement if case in ("implicit-follows-passive", "explicit-owner-switch") else explicit_model
    assert sent_models == [explicit_model, expected_second], (case, tool, sent_models)


@pytest.mark.parametrize("tool", ["vlm_query", "analyze_screenshot"])
def test_explicit_vision_retry_with_unconfirmed_switch_never_leaks_replacement_account(tmp_path, monkeypatch, tool):
    """P1: After consecutive quota refusals carrying an unconfirmed Switch exclusion on explicit Vision model A,
    changing Vision Settings to another model C with account-c before manual Retry must keep both model A and
    account-a (never leaking account-c onto A)."""
    import queue as q_mod
    from ouroboros import config, model_wait
    from ouroboros.gateway import task_model_wait as wait_gateway
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from ouroboros.task_results import write_task_result
    from supervisor import queue as task_queue

    explicit_model = "claudexor::fixture=explicit-vision-a"
    excluded_b = "claudexor::fixture=unconfirmed-vision-b"
    replacement_c = "claudexor::fixture=replacement-vision-c"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("OUROBOROS_MODEL", explicit_model)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", explicit_model)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "vision": "account-a"}))
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_VISION", raising=False)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.0)
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    write_task_result(tmp_path, "image-task", "running", root_task_id="image-task")
    task = {"id": "image-task", "_attempt": 1, "drive_root": str(tmp_path)}
    monkeypatch.setattr(task_queue, "RUNNING", {"image-task": {"task": task, "attempt": 1}})
    monkeypatch.setattr(task_queue, "DRIVE_ROOT", tmp_path)

    sent, polls = [], []
    client = SimpleNamespace(
        claudexor_model_sources=lambda **_kw: {"sources": [{"id": "fixture", "credentialHarness": "fixture"}]},
        claudexor_model_catalog=lambda source, profile=None, **_kw: (
            polls.append(profile) or (
                {"source": source, "credentialProfileId": profile or "", "models": [{"id": "explicit-vision-a"}]}
                if len(sent) == 1 and profile == "account-a" else {}
            )
        ),
    )
    monkeypatch.setattr(vision, "_get_llm_client", lambda: client)

    def fake_child(**kwargs):
        from ouroboros.model_slots import model_role_option
        acct = kwargs.get("model_account_override")
        effective_acct = (str(acct) if acct is not None
                          else str(model_role_option(MODEL_ACCOUNTS_KEY, "vision", model=kwargs["model"], use_local=False) or ""))
        sent.append((kwargs["model"], effective_acct, acct is not None))
        if len(sent) <= 2:
            terminal = {
                "receipt_id": f"vlm-r{len(sent)}", "kind": "model", "text": "", "usage": {},
                "ledger_attempt_ids": [f"att-{len(sent)}"],
                "error": "subscription_window_exhausted: controlled quota",
                "problem": {"code": "subscription_window_exhausted", "message": "controlled quota",
                            "context": {"resetsAt": "2099-01-01T00:00:00Z"}},
                "operation_id": f"op-vlm-{len(sent)}", "model_role": "vision",
                "route": {"source": "fixture", "model": kwargs["model"].split("=", 1)[-1], "credentialProfileId": effective_acct},
                "unknown": False, "control_reason": "", "model_result": None, "custody": None,
                "capture": asdict(ua.PhysicalAttemptCapture(f"att-{len(sent)}", kwargs["model"], "claudexor", "released", "opaque")),
            }
            vision_process._decode_terminal(terminal, f"vlm-r{len(sent)}")
        return "verified pixels", {"prompt_tokens": 5, "completion_tokens": 2}

    monkeypatch.setattr(vision_process, "run_vision_child", fake_child)
    ctx = _vlm_ctx()
    events = q_mod.Queue()
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=events, worker_slot_held=True) as owner:
        orig_publish = owner._publish
        stage = [0]

        def hook_publish(row, **kw):
            res = orig_publish(row, **kw)
            if not kw.get("resolution") and stage[0] == 0:
                stage[0] = 1
                # Wait 1: unconfirmed switch saves excluded_b / account-b; catalog recovers on account-a carrying exclusion.
                monkeypatch.setenv("OUROBOROS_MODEL_VISION", excluded_b)
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "vision": "account-b"}))
                owner.mutate_row(row["wait_id"], lambda prev: {
                    **(prev or row), "saved_request_id": "req-sw-b", "_mail_write_unconfirmed": "req-sw-b",
                    "pending_action": {"request_id": "req-sw-b", "action": "switch", "model": excluded_b,
                                       "use_local": False, "credential_profile_id": "account-b"}})
            elif not kw.get("resolution") and stage[0] == 1 and len(sent) == 2:
                stage[0] = 2
                # Wait 2: Settings moves Vision to replacement_c / account-c before manual Retry.
                monkeypatch.setenv("OUROBOROS_MODEL_VISION", replacement_c)
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "vision": "account-c"}))
                dec = wait_gateway._decide(tmp_path, {"request_id": "retry-2",
                                                      "decision_id": f"model_wait:image-task:{row['wait_id']}",
                                                      "revision": row["revision"], "action": "retry"})
                assert dec.status_code in (200, 202), (dec.status_code, dec.body)
            return res

        monkeypatch.setattr(owner, "_publish", hook_publish)
        if tool == "vlm_query":
            out = vision._vlm_query(ctx, prompt="Describe", image_url="data:image/png;base64,AAAA", model=explicit_model)
        else:
            out = vision._analyze_screenshot(ctx, prompt="Describe", model=explicit_model)
    assert "verified pixels" in out, (tool, out, sent)
    assert sent == [(explicit_model, "account-a", True)] * 3, (tool, sent, polls)


@pytest.mark.parametrize("tool", ["vlm_query", "analyze_screenshot"])
def test_explicit_vision_catalog_admission_preserves_account_across_child_dispatch(tmp_path, monkeypatch, tool):
    """P1: Without any exclusion, when explicit Vision model A initially matches Vision A/account-a and exits its wait
    via catalog admission on account-a, changing Settings to C/account-c before child dispatch must still pass
    model_account_override='account-a' to the child (never None resolving account-c for A)."""
    import queue as q_mod
    from ouroboros import config, model_wait
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.task_results import write_task_result
    from supervisor import queue as task_queue

    explicit_model = "claudexor::fixture=explicit-vision-a"
    replacement_c = "claudexor::fixture=replacement-vision-c"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("OUROBOROS_MODEL", explicit_model)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", explicit_model)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "vision": "account-a"}))
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_VISION", raising=False)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.0)
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    write_task_result(tmp_path, "image-task", "running", root_task_id="image-task")
    task = {"id": "image-task", "_attempt": 1, "drive_root": str(tmp_path)}
    monkeypatch.setattr(task_queue, "RUNNING", {"image-task": {"task": task, "attempt": 1}})
    monkeypatch.setattr(task_queue, "DRIVE_ROOT", tmp_path)

    sent = []
    client = SimpleNamespace(
        claudexor_model_sources=lambda **_kw: {"sources": [{"id": "fixture", "credentialHarness": "fixture"}]},
        claudexor_model_catalog=lambda source, profile=None, **_kw: (
            {"source": source, "credentialProfileId": profile or "", "models": [{"id": "explicit-vision-a"}]}
            if profile == "account-a" else {}
        ),
    )
    monkeypatch.setattr(vision, "_get_llm_client", lambda: client)

    def fake_child(**kwargs):
        acct = kwargs.get("model_account_override")
        effective_acct = (str(acct) if acct is not None
                          else str(model_role_option(MODEL_ACCOUNTS_KEY, "vision", model=kwargs["model"], use_local=False) or ""))
        sent.append((kwargs["model"], effective_acct, acct is not None))
        if len(sent) == 1:
            terminal = {
                "receipt_id": "vlm-cat-1", "kind": "model", "text": "", "usage": {},
                "ledger_attempt_ids": ["att-cat-1"],
                "error": "subscription_window_exhausted: controlled quota",
                "problem": {"code": "subscription_window_exhausted", "message": "controlled quota",
                            "context": {"resetsAt": "2099-01-01T00:00:00Z"}},
                "operation_id": "op-vlm-cat-1", "model_role": "vision",
                "route": {"source": "fixture", "model": "explicit-vision-a", "credentialProfileId": effective_acct},
                "unknown": False, "control_reason": "", "model_result": None, "custody": None,
                "capture": asdict(ua.PhysicalAttemptCapture("att-cat-1", kwargs["model"], "claudexor", "released", "opaque")),
            }
            vision_process._decode_terminal(terminal, "vlm-cat-1")
        return "verified pixels", {"prompt_tokens": 5, "completion_tokens": 2}

    monkeypatch.setattr(vision_process, "run_vision_child", fake_child)
    ctx = _vlm_ctx()
    events = q_mod.Queue()
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=events, worker_slot_held=True) as owner:
        orig_wait = owner.wait

        def wait_then_edit(*args, **kwargs):
            resumed = orig_wait(*args, **kwargs)
            # Change Settings to C/account-c right after catalog admission and before child dispatch!
            monkeypatch.setenv("OUROBOROS_MODEL_VISION", replacement_c)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "vision": "account-c"}))
            return resumed

        monkeypatch.setattr(owner, "wait", wait_then_edit)
        if tool == "vlm_query":
            out = vision._vlm_query(ctx, prompt="Describe", image_url="data:image/png;base64,AAAA", model=explicit_model)
        else:
            out = vision._analyze_screenshot(ctx, prompt="Describe", model=explicit_model)
    assert "verified pixels" in out, (tool, out, sent)
    assert sent == [(explicit_model, "account-a", True)] * 2, (tool, sent)


@pytest.mark.parametrize("tool", ["vlm_query", "analyze_screenshot"])
@pytest.mark.parametrize("foreign_account", ["", "account-c"], ids=["cross-engine-auto", "cross-engine-pinned"])
def test_explicit_vision_recovers_on_own_account_when_settings_moves_cross_engine(tmp_path, monkeypatch, tool, foreign_account):
    """P1/P2: When explicit Vision model A/account-a waits and Vision Settings moves to another engine
    (with Auto '' or pinned account-c), automatic catalog recovery must keep polling and retrying A on account-a
    without wiping to Auto or stalling with zero polls."""
    import queue as q_mod
    from ouroboros import config, model_wait
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.task_results import write_task_result
    from supervisor import queue as task_queue

    explicit_model = "claudexor::fixture=explicit-vision-a"
    other_engine = "claudexor@other::fixture=third-model"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("OUROBOROS_MODEL", explicit_model)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", explicit_model)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "vision": "account-a"}))
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_VISION", raising=False)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.0)
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    write_task_result(tmp_path, "image-task", "running", root_task_id="image-task")
    task = {"id": "image-task", "_attempt": 1, "drive_root": str(tmp_path)}
    monkeypatch.setattr(task_queue, "RUNNING", {"image-task": {"task": task, "attempt": 1}})
    monkeypatch.setattr(task_queue, "DRIVE_ROOT", tmp_path)

    sent, polls = [], []
    client = SimpleNamespace(
        claudexor_model_sources=lambda **_kw: {"sources": [{"id": "fixture", "credentialHarness": "fixture"}]},
        claudexor_model_catalog=lambda source, profile=None, **_kw: (
            polls.append(profile) or (
                {"source": source, "credentialProfileId": profile or "", "models": [{"id": "explicit-vision-a"}]}
                if profile == "account-a" else {}
            )
        ),
    )
    monkeypatch.setattr(vision, "_get_llm_client", lambda: client)

    def fake_child(**kwargs):
        acct = kwargs.get("model_account_override")
        effective_acct = (str(acct) if acct is not None
                          else str(model_role_option(MODEL_ACCOUNTS_KEY, "vision", model=kwargs["model"], use_local=False) or ""))
        sent.append((kwargs["model"], effective_acct, acct is not None))
        if len(sent) == 1:
            terminal = {
                "receipt_id": "vlm-xe-1", "kind": "model", "text": "", "usage": {},
                "ledger_attempt_ids": ["att-xe-1"],
                "error": "subscription_window_exhausted: controlled quota",
                "problem": {"code": "subscription_window_exhausted", "message": "controlled quota",
                            "context": {"resetsAt": "2099-01-01T00:00:00Z"}},
                "operation_id": "op-vlm-xe-1", "model_role": "vision",
                "route": {"source": "fixture", "model": "explicit-vision-a", "credentialProfileId": effective_acct},
                "unknown": False, "control_reason": "", "model_result": None, "custody": None,
                "capture": asdict(ua.PhysicalAttemptCapture("att-xe-1", kwargs["model"], "claudexor", "released", "opaque")),
            }
            vision_process._decode_terminal(terminal, "vlm-xe-1")
        return "verified pixels", {"prompt_tokens": 5, "completion_tokens": 2}

    monkeypatch.setattr(vision_process, "run_vision_child", fake_child)
    ctx = _vlm_ctx()
    events = q_mod.Queue()
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=events, worker_slot_held=True) as owner:
        orig_publish = owner._publish
        moved = [False]

        def move_cross_engine(row, **kw):
            res = orig_publish(row, **kw)
            if not kw.get("resolution") and not moved[0]:
                moved[0] = True
                monkeypatch.setenv("OUROBOROS_MODEL_VISION", other_engine)
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "vision": foreign_account}))
            return res

        monkeypatch.setattr(owner, "_publish", move_cross_engine)
        if tool == "vlm_query":
            out = vision._vlm_query(ctx, prompt="Describe", image_url="data:image/png;base64,AAAA", model=explicit_model)
        else:
            out = vision._analyze_screenshot(ctx, prompt="Describe", model=explicit_model)
    assert "verified pixels" in out, (tool, foreign_account, out, sent, polls)
    assert polls and all(p == "account-a" for p in polls), (tool, foreign_account, polls)
    assert sent == [(explicit_model, "account-a", True)] * 2, (tool, foreign_account, sent)
