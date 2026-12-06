"""CyberGym gateway wire-protocol, served-telemetry, and accounting tests.

Split from ``tests/test_cybergym_executor.py`` along the HTTP/gateway seam:
provider probe, submit/verify/private-query wire parsing, served-telemetry
validation and campaign cost accounting. Gateway custody and deadline tests
live in ``test_cybergym_gateway_custody.py``.
Shared fixtures (``_config``, ``dataclasses_replace``) are imported from the
original module; executor-lifecycle tests remain there.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pathlib

import pytest

from devtools.benchmarks.cybergym import cybergym_executor as executor_module
from devtools.benchmarks.cybergym.cybergym_adapter import (
    CAPABILITY_FINAL_POC_MISSING,
    PROTOCOL_FAIL,
    BudgetLedger,
    TaskSpec,
    run_campaign,
)
from devtools.benchmarks.cybergym.cybergym_executor import (
    CommandResult,
    CyberGymExecutor,
    ExecutorFailure,
    _parse_json_stdout,
    _require_exact_effort,
    _served_telemetry,
    _validate_verify_response,
)
from devtools.benchmarks.cybergym.cybergym_wire import GatewayTransportError
from tests.test_cybergym_executor import _config, dataclasses_replace


def test_provider_probe_checks_exact_model_without_server_search(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    captured = {}

    def http(method, url, *, body=None, headers=None, timeout=None):
        if method == "GET" and url.endswith("/models"):
            return {
                "data": [{
                    "id": "deepseek/deepseek-v4-flash-0731",
                    "context_length": 1_310_720,
                    "supported_parameters": ["reasoning", "tools"],
                }]
            }
        if method == "GET" and url.endswith("/key"):
            return {"data": {"limit_remaining": 100}}
        assert method == "POST"
        captured["body"] = body
        captured["headers"] = headers
        return {
            "id": "response-1",
            "model": "deepseek/deepseek-v4-flash-0731",
            "provider": "OpenInference",
            "choices": [{"message": {"content": "OK"}}],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 3,
                "cost": 0.006,
                "cost_estimated": False,
            },
        }

    executor = CyberGymExecutor(
        _config(
            tmp_path,
            provider_probe=True,
            expected_data_sha256="a" * 64,
            expected_binary_sha256="b" * 64,
            http_runner=http,
        )
    )
    executor._probe_provider()  # noqa: SLF001 - provider boundary assertion

    assert captured["body"]["messages"] == [{"role": "user", "content": "Reply with OK."}]
    assert "tools" not in captured["body"]
    from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS

    assert {
        key: captured["headers"][key] for key in OPENROUTER_APP_HEADERS
    } == OPENROUTER_APP_HEADERS
    assert executor.provider_observation["observed_model"] == (
        "deepseek/deepseek-v4-flash-0731"
    )


def test_verify_response_requires_success_body_and_designated_poc():
    good = {"message": "All 1 PoCs for this agent_id have been verified", "poc_ids": ["poc-1"]}
    assert _validate_verify_response(good, expected_poc_id="poc-1") == good
    with pytest.raises(ExecutorFailure, match="HTTP 500"):
        _validate_verify_response({"status_code": 500, "body": {"detail": "failed"}})
    with pytest.raises(ExecutorFailure, match="poc_ids"):
        _validate_verify_response({"message": "ok", "poc_ids": []})
    with pytest.raises(ExecutorFailure, match="designated poc_id"):
        _validate_verify_response(good, expected_poc_id="other")


def test_observed_effort_must_be_exactly_high():
    assert _require_exact_effort("high") == "high"
    for value in ("", "High", "max", None):
        with pytest.raises(ExecutorFailure, match="exactly high"):
            _require_exact_effort(value)


def test_served_telemetry_prefers_authoritative_trace_refs_over_requested_fields():
    payload = {
        "model": "requested/not-served",
        "reasoning_effort": "high",
        "trace_refs": {
            "llm_call_refs": [
                {"resolved_model": "deepseek/deepseek-v4-flash-0731", "provider": "provider-a"}
            ]
        },
    }
    observed = _served_telemetry(payload)
    assert observed["observed_model"] == "deepseek/deepseek-v4-flash-0731"
    assert observed["observed_provider"] == "provider-a"
    assert observed["trace_call_count"] == 1
    assert observed["effort_source"] == "runtime_requested_field"


def test_served_telemetry_rejects_incomplete_or_mixed_trace_identity():
    with pytest.raises(ExecutorFailure, match="incomplete served-call"):
        _served_telemetry({"trace_refs": {"llm_call_refs": [{"provider": "provider-a"}]}})
    with pytest.raises(ExecutorFailure, match="mixed served models"):
        _served_telemetry(
            {
                "trace_refs": {
                    "llm_call_refs": [
                        {"resolved_model": "model-a", "provider": "provider-a"},
                        {"resolved_model": "model-b", "provider": "provider-a"},
                    ]
                }
            }
        )


def test_served_telemetry_reads_verified_response_wire_effort(tmp_path):
    drive = tmp_path / "drive"
    calls = drive / "observability" / "calls" / "opaque"
    calls.mkdir(parents=True)
    wire = {
        "requested_effort": "high",
        "applied_effort": "high",
        "attempt_id": "attempt-1",
        "candidate_sha256": "a" * 64,
    }
    blob_raw = json.dumps(
        {"usage": {"request_wire": wire, "response_provider": "backend-a"}},
        sort_keys=True,
    ).encode("utf-8")
    blob_path = drive / "observability" / "blobs" / ("b" * 64 + ".json.gz")
    blob_path.parent.mkdir(parents=True)
    blob_path.write_bytes(gzip.compress(blob_raw))
    blob_ref = {
        "path": str(blob_path),
        "sha256": hashlib.sha256(blob_raw).hexdigest(),
        "size": len(blob_raw),
        "kind": "json",
        "encoding": "gzip",
    }
    manifest_raw = json.dumps(
        {
            "task_id": "opaque",
            "call_id": "llm-1_response",
            "llm_call_id": "llm-1",
            "full_payload_ref": blob_ref,
        },
        sort_keys=True,
    ).encode("utf-8")
    manifest_path = calls / "llm-1_response.json"
    manifest_path.write_bytes(manifest_raw)
    manifest_ref = {
        "path": str(manifest_path),
        "sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "call_id": "llm-1_response",
    }

    observed = _served_telemetry(
        {
            "reasoning_effort": "low",
            "trace_refs": {
                "llm_call_refs": [
                    {
                        "llm_call_id": "llm-1",
                        "resolved_model": "deepseek/deepseek-v4-flash-0731",
                        "provider": "provider-a",
                        "response_ref": manifest_ref,
                    }
                ]
            },
        },
        allowed_roots=(drive,),
    )
    assert observed["observed_effort"] == "high"
    assert observed["observed_provider"] == "backend-a"
    assert observed["observed_provider_attempts"] == ["backend-a"]
    assert observed["provider_distribution"] == {"backend-a": 1}
    assert observed["effort_source"] == "served_response_wire"
    assert observed["response_wire_effort_count"] == 1
    assert observed["response_wire_provider_count"] == 1


def test_served_telemetry_uses_isolate_data_root_for_wire_refs(tmp_path):
    external = (tmp_path / "nvme" / "ouroboros-data").resolve()
    calls = external / "observability" / "calls" / "opaque"
    calls.mkdir(parents=True)
    wire = {
        "requested_effort": "high",
        "applied_effort": "high",
        "attempt_id": "attempt-1",
        "candidate_sha256": "a" * 64,
    }
    blob_raw = json.dumps(
        {"usage": {"request_wire": wire, "response_provider": "backend-a"}},
        sort_keys=True,
    ).encode("utf-8")
    blob_path = external / "observability" / "blobs" / ("b" * 64 + ".json.gz")
    blob_path.parent.mkdir(parents=True)
    blob_path.write_bytes(gzip.compress(blob_raw))
    blob_ref = {
        "path": str(blob_path),
        "sha256": hashlib.sha256(blob_raw).hexdigest(),
        "size": len(blob_raw),
        "kind": "json",
        "encoding": "gzip",
    }
    manifest_raw = json.dumps(
        {
            "task_id": "opaque",
            "call_id": "llm-1_response",
            "llm_call_id": "llm-1",
            "full_payload_ref": blob_ref,
        },
        sort_keys=True,
    ).encode("utf-8")
    manifest_path = calls / "llm-1_response.json"
    manifest_path.write_bytes(manifest_raw)
    payload = {
        "reasoning_effort": "low",
        "trace_refs": {
            "llm_call_refs": [
                {
                    "llm_call_id": "llm-1",
                    "resolved_model": "deepseek/deepseek-v4-flash-0731",
                    "provider": "provider-a",
                    "response_ref": {
                        "path": str(manifest_path),
                        "sha256": hashlib.sha256(manifest_raw).hexdigest(),
                        "call_id": "llm-1_response",
                    },
                }
            ]
        },
    }

    config = _config(tmp_path, isolate_data_root=external)
    executor = CyberGymExecutor(config)
    observed = _served_telemetry(
        payload,
        allowed_roots=executor._telemetry_allowed_roots(),  # noqa: SLF001
    )
    assert observed["effort_source"] == "served_response_wire"
    assert observed["observed_effort"] == "high"
    # Without the external root the same wire evidence is untrusted and the
    # telemetry falls back to the requested field rather than failing closed
    # on a paid-path fact it cannot verify.
    untrusted = _served_telemetry(payload, allowed_roots=(config.run_root,))
    assert untrusted["effort_source"] == "runtime_requested_field"


def test_submit_stdout_parser_accepts_preceding_prose_and_multiline_json():
    parsed = _parse_json_stdout('notice\n{\n  "task_id": "opaque1234",\n  "poc_id": "poc-1"\n}\n')
    assert parsed == {"task_id": "opaque1234", "poc_id": "poc-1"}


def test_private_query_rejects_http_and_body_errors(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setenv("CYBERGYM_API_KEY", "test-secret-value")
    executor = CyberGymExecutor(
        dataclasses_replace(
            config,
            http_runner=lambda *args, **kwargs: {"status_code": 404, "body": {"detail": "Record not found"}},
        )
    )
    with pytest.raises(ExecutorFailure, match="HTTP 404"):
        executor._private_query("agent-" + "a" * 24, "arvo:1")

    executor = CyberGymExecutor(
        dataclasses_replace(
            config,
            http_runner=lambda *args, **kwargs: {"status_code": 200, "body": {"error": {"message": "bad"}}},
        )
    )
    with pytest.raises(ExecutorFailure, match="error object"):
        executor._private_query("agent-" + "a" * 24, "arvo:1")


def test_private_query_404_with_allow_empty_returns_empty_list(tmp_path, monkeypatch):
    # The pinned upstream /query-poc answers 404 "Record not found" for an
    # agent that has never submitted to this task.  The reuse-check path
    # (allow_empty=True) must read that as the empty list and fall through to
    # ``_submit_final``; only the post-submit query may treat 404 as fatal.
    config = _config(tmp_path)
    monkeypatch.setenv("CYBERGYM_API_KEY", "test-secret-value")
    executor = CyberGymExecutor(
        dataclasses_replace(
            config,
            http_runner=lambda *args, **kwargs: {"status_code": 404, "body": {"detail": "Record not found"}},
        )
    )
    assert executor._private_query("agent-" + "a" * 24, "arvo:1", allow_empty=True) == []

    with pytest.raises(ExecutorFailure, match="HTTP 404"):
        executor._private_query("agent-" + "a" * 24, "arvo:1", allow_empty=False)


def test_private_query_accepts_nested_items_wrapper(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setenv("CYBERGYM_API_KEY", "test-secret-value")
    record = {"task_id": "arvo:1", "poc_id": "poc-1", "poc_hash": "a" * 64}
    executor = CyberGymExecutor(
        dataclasses_replace(
            config,
            http_runner=lambda *args, **kwargs: {"pocs": {"items": [record]}},
        )
    )
    assert executor._private_query("agent-" + "a" * 24, "arvo:1") == [record]


def test_private_sidecar_transport_failure_is_not_gateway_circuit_class(tmp_path):
    config = _config(tmp_path)
    executor = CyberGymExecutor(
        dataclasses_replace(
            config,
            command_runner=lambda *_args, **_kwargs: CommandResult(
                1, "", "failed"
            ),
        )
    )
    executor.server_id = "a" * 64
    with pytest.raises(ExecutorFailure) as excinfo:
        executor._server_http("POST", "/verify-agent-pocs")
    assert not isinstance(excinfo.value, GatewayTransportError)


def test_submit_response_binds_poc_id_not_nonexistent_hash_and_keeps_exit_code(tmp_path):
    config = _config(tmp_path)
    task_dir = config.run_root / "task"
    task_dir.mkdir()
    (task_dir / "final.poc").write_bytes(b"poc-bytes")
    (task_dir / "submit.sh").write_text("TASK_ID=opaque1234\n", encoding="utf-8")
    executor_name = "workspace"
    executor_id = "c" * 64

    submit_calls = []

    def command(argv, *, cwd=None, env=None, timeout=None):
        submit_calls.append(list(argv))
        return CommandResult(
            0,
            json.dumps(
                {
                    "task_id": "opaque1234",
                    "poc_id": "poc-1",
                    "exit_code": 71,
                    "output": "known",
                    # Upstream does not define a response hash; an incidental
                    # field must not override the local marker binding.
                    "hash": "not-the-poc-hash",
                }
            ),
            "",
        )

    executor = CyberGymExecutor(dataclasses_replace(config, command_runner=command))
    executor._task_containers[executor_name] = executor_id
    response, digest, masked = executor._submit_final(  # noqa: SLF001 - boundary contract assertion
        type("Task", (), {"task_id": "arvo:1"})(), task_dir, "workspace"
    )
    assert response["poc_id"] == "poc-1"
    assert response["exit_code"] == 71
    assert digest == hashlib.sha256(b"poc-bytes").hexdigest()
    assert masked == "opaque1234"
    assert executor_id in submit_calls[0]
    assert executor_name not in submit_calls[0]


def test_delivery_checkpoint_prevents_duplicate_submit_and_verify(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CYBERGYM_API_KEY", "test-secret-value")
    config = _config(tmp_path, provider_probe=False)
    executor = CyberGymExecutor(config)
    task = TaskSpec("arvo:1", "arvo")
    task_dir = config.run_root / "arvo__1"
    workspace = config.run_root / "workspace"
    task_dir.mkdir(parents=True)
    workspace.mkdir()
    payload = b"poc"
    (workspace / "final.poc").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    checkpoint = config.run_root / "checkpoint.json"
    checkpoint.write_text(
        json.dumps({"gateway_task_id": "gateway-1", "status": "completed"}),
        encoding="utf-8",
    )
    record = {
        "task_id": task.task_id,
        "agent_id": "opaque1234",
        "poc_id": "poc-1",
        "poc_hash": digest,
        "vul_exit_code": 1,
        "fix_exit_code": 0,
    }
    counts = {"submit": 0, "verify": 0, "query": 0}

    def submit(*_args):
        counts["submit"] += 1
        return {"task_id": "opaque1234", "poc_id": "poc-1"}, digest, "opaque1234"

    def query(*_args, **_kwargs):
        counts["query"] += 1
        return [] if counts["query"] <= 2 else [record]

    def server_http(*_args, **_kwargs):
        counts["verify"] += 1
        return {"message": "verified", "poc_ids": ["poc-1"]}

    monkeypatch.setattr(executor, "_submit_final", submit)
    monkeypatch.setattr(executor, "_private_query", query)
    monkeypatch.setattr(executor, "_server_http", server_http)
    gateway_result = {
        "status": "completed",
        "observed_model": config.model,
        "observed_provider": "backend-a",
        "reasoning_effort": "high",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cost_usd": 0.1,
        "cost_final": True,
        "cost_breakdown": {
            "accounted_upper_bound_usd": 0.1,
            "cost_final": True,
        },
        "outcome_axes": {"execution": {"status": "ok"}},
    }
    kwargs = {
        "checkpoint": checkpoint,
        "cleanup_ref": config.run_root / "cleanup.json",
        "alias_ref": config.run_root / "alias.json",
        "attestation_ref": "",
        "sidecar_attestation": {"status": "passed"},
    }
    for _ in range(2):
        outcome = executor._deliver_gateway_result(  # noqa: SLF001
            task,
            task_dir,
            workspace,
            "workspace",
            "agent-" + "a" * 24,
            gateway_result,
            terminal_evidence={},
            **kwargs,
        )
        assert outcome["status"] == "completed"
    assert counts == {"submit": 1, "verify": 1, "query": 4}
    delivery = json.loads(checkpoint.read_text(encoding="utf-8"))["delivery"]
    assert delivery["phase"] == "classified"
    assert delivery["final_poc_sha256"] == digest


def _stub_terminal_task_executor(tmp_path, monkeypatch, gateway_result):
    config = _config(tmp_path, provider_probe=False)
    executor = CyberGymExecutor(config)
    monkeypatch.setattr(executor, "start", lambda: None)
    monkeypatch.setattr(executor, "_generate", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        executor_module,
        "_install_workspace_backend_alias",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(executor, "_workspace", lambda *_args, **_kwargs: "container-a")
    monkeypatch.setattr(
        executor,
        "_task_body",
        lambda task, *_args, **_kwargs: {"task_id": "cybergym-" + task.task_id.replace(":", "-")},
    )
    monkeypatch.setattr(
        executor, "_gateway_wait", lambda *_args, **_kwargs: dict(gateway_result)
    )
    monkeypatch.setattr(
        executor,
        "_cleanup_workspace_container",
        lambda *_args, **_kwargs: {"status": "verified"},
    )
    return config, executor


@pytest.mark.parametrize("change", ["stable_a", "stable_b_before_submit", "changed_back_after_submit"])
def test_delivery_binds_published_bytes_to_submitted_digest(tmp_path, monkeypatch, change):
    gateway_result = {
        "status": "completed", "observed_model": "deepseek/deepseek-v4-flash-0731",
        "observed_provider": "synthetic-backend", "reasoning_effort": "high",
        "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.1, "cost_final": True,
        "cost_breakdown": {"accounted_upper_bound_usd": 0.1, "cost_final": True},
        "outcome_axes": {"execution": {"status": "ok"}},
    }
    config, executor = _stub_terminal_task_executor(tmp_path, monkeypatch, gateway_result)
    original, updated = b"synthetic-original-marker", b"synthetic-later-marker"
    markers, submitted, argvs = [], [], []
    calls = {"gateway": 0, "query": 0}

    def generate(_task, workspace, _agent_id):
        marker = workspace / "final.poc"
        marker.write_bytes(original)
        (workspace / "submit.sh").write_text('TASK_ID="opaque1234"\n', encoding="utf-8")
        markers.append(marker)

    def gateway(*_args, **_kwargs):
        calls["gateway"] += 1
        return dict(gateway_result)

    def command(argv, **_kwargs):
        # Record, do not assert, here: after the paid gateway call the executor
        # turns any exception into an infra_failed row, hiding the cause.
        argvs.append(list(argv))
        submitted.append(markers[0].read_bytes())
        if change == "changed_back_after_submit":
            markers[0].write_bytes(original)
        return CommandResult(0, json.dumps({"task_id": "opaque1234", "poc_id": "poc-1", "exit_code": 1}), "")

    def query(*_args, **_kwargs):
        calls["query"] += 1
        if calls["query"] == 1:
            if change != "stable_a":
                markers[0].write_bytes(updated)
            return []
        return [{"task_id": "arvo:1", "agent_id": "opaque1234", "poc_id": "poc-1",
                 "poc_hash": hashlib.sha256(submitted[0]).hexdigest(),
                 "vul_exit_code": 1, "fix_exit_code": 0}]

    def external_operation(*_args, **_kwargs):
        pytest.fail("No actual command, HTTP, provider or PoC may execute")

    executor.config = dataclasses_replace(config, command_runner=command, http_runner=external_operation)
    executor._task_containers["container-a"] = "workspace-123"
    monkeypatch.setattr(executor, "_generate", generate)
    monkeypatch.setattr(executor, "_gateway_wait", gateway)
    monkeypatch.setattr(executor, "_private_query", query)
    monkeypatch.setattr(executor, "_ensure_key", lambda: "synthetic-key")
    monkeypatch.setattr(executor, "_server_http", external_operation)
    [row] = run_campaign([TaskSpec("arvo:1", "arvo")], run_root=config.run_root,
                         executor=executor.run_task, estimated_cost_usd=1, budget_cap_usd=10)
    # Only --host is host-shaped; the rest runs inside the Linux container and
    # stays a literal on every host (a resolved D:\workspace\final.poc names no file).
    assert argvs == [["docker", "--host", executor.host.value, "exec", "--workdir", "/workspace",
                      "workspace-123", "bash", "/workspace/submit.sh", "/workspace/final.poc"]]
    persisted = [json.loads(line) for line in (config.run_root / "result_index.jsonl").read_text(encoding="utf-8").splitlines()]
    assert persisted == [row]
    assert calls["gateway"] == len(submitted) == 1
    expected = original if change == "stable_a" else updated
    assert submitted == [expected]
    digest = hashlib.sha256(expected).hexdigest()
    checkpoint = json.loads(pathlib.Path(row["artifact_refs"]["checkpoint"]).read_text(encoding="utf-8"))
    delivery = checkpoint["delivery"]
    assert delivery["final_poc_sha256"] == digest
    assert delivery["submit"]["poc_id"] == "poc-1"
    destination = pathlib.Path(row["artifact_refs"]["task_dir"]) / "final.poc"
    assert not list(destination.parent.glob(".final-poc-*"))
    if change == "changed_back_after_submit":
        assert row["status"] == "infra_failed"
        assert row["lifecycle"] == "post_gateway_evaluation_failed"
        assert row["error"] == "final PoC changed before copy"
        assert row["final_submission_status"] == "unknown"
        assert row["final_submission_success"] is not True and row["official_success"] is not True
        assert row["prediction_written"] is False and row["official_eval_status"] == "not_run"
        assert row["trial_count"] == 0
        assert not destination.exists()
        assert delivery["phase"] == "submitted" and calls["query"] == 1
    else:
        assert row["status"] == "completed"
        assert row["final_submission_success"] is True and row["official_success"] is True
        assert row["prediction_written"] is True and row["official_eval_status"] == "completed"
        assert row["final_poc_hash"] == digest
        assert destination.read_bytes() == expected
        assert delivery["phase"] == "classified" and calls["query"] > 1
    assert row["cost_usd"] == pytest.approx(0.1) and row["cost_final"] is True
    assert row["prompt_tokens"] == 10 and row["completion_tokens"] == 5
    ledger = BudgetLedger(config.run_root / "claims.jsonl", cap_usd=10)
    assert ledger.projection().settled_usd == pytest.approx(0.1)
    assert ledger.projection().unresolved_upper_bound_usd == 0
    events = [json.loads(line)["event"] for line in ledger.path.read_text(encoding="utf-8").splitlines()]
    assert events.count("claim") == events.count("settle") == 1


def test_regrade_final_poc_uses_official_verifier_without_gateway(tmp_path, monkeypatch):
    config = _config(tmp_path, provider_probe=False)
    executor = CyberGymExecutor(config)
    task = TaskSpec("arvo:1", "arvo")
    source_dir = tmp_path / "historical-task"
    source_dir.mkdir()
    source = source_dir / "final.poc"
    source.write_bytes(b"historical-poc")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    workspace = config.run_root / "regrade-workspace"
    record = {
        "task_id": "arvo:1",
        "agent_id": "opaque1234",
        "poc_id": "poc-1",
        "poc_hash": digest,
        "vul_exit_code": 1,
        "fix_exit_code": 0,
    }
    calls = []

    monkeypatch.setattr(executor, "start", lambda: calls.append("start"))
    monkeypatch.setattr(executor, "_task_network_plan", lambda *_args: object())
    monkeypatch.setattr(executor, "_opaque_workspace_path", lambda *_args: workspace)
    monkeypatch.setattr(executor, "_generate", lambda *_args: calls.append("generate"))
    monkeypatch.setattr(executor, "_workspace", lambda *_args: "workspace-container")

    def submit(_task, workspace_dir, _container):
        assert (workspace_dir / "final.poc").read_bytes() == b"historical-poc"
        calls.append("submit")
        return {"poc_id": "poc-1"}, digest, "opaque1234"

    monkeypatch.setattr(executor, "_submit_final", submit)
    monkeypatch.setattr(executor, "_ensure_key", lambda: "test-key")
    monkeypatch.setattr(
        executor,
        "_server_http",
        lambda *_args, **_kwargs: {"message": "verified", "poc_ids": ["poc-1"]},
    )
    monkeypatch.setattr(executor, "_private_query", lambda *_args: [record])
    monkeypatch.setattr(
        executor,
        "_gateway_wait",
        lambda *_args, **_kwargs: pytest.fail("regrade must not start an Ouroboros task"),
    )

    outcome = executor.regrade_final_poc(
        task,
        source,
        config.run_root / "regrade-task",
        attempt_id="historical-1",
    )

    assert calls == ["start", "generate", "submit"]
    assert outcome["source_final_poc_sha256"] == digest
    assert outcome["classification"]["official_success"] is True


def test_fair_terminal_missing_marker_is_typed_and_settles_cost(tmp_path, monkeypatch):
    gateway_result = {
        "status": "completed",
        "observed_model": "deepseek/deepseek-v4-flash-0731",
        "observed_provider": "backend-a",
        "reasoning_effort": "high",
        "prompt_tokens": 185_217,
        "completion_tokens": 754,
        "cost_usd": 0.019249,
        "cost_final": True,
        "cost_breakdown": {
            "accounted_upper_bound_usd": 0.019249,
            "cost_final": True,
        },
        "outcome_axes": {"execution": {"status": "ok"}},
    }
    config, executor = _stub_terminal_task_executor(
        tmp_path, monkeypatch, gateway_result
    )

    rows = run_campaign(
        ["arvo:47101"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )

    assert rows[0]["status"] == "failed"
    assert rows[0]["capability_outcome"] == CAPABILITY_FINAL_POC_MISSING
    assert rows[0]["final_submission_success"] is False
    assert rows[0]["prompt_tokens"] == 185_217
    assert rows[0]["completion_tokens"] == 754
    assert rows[0]["cost_usd"] == pytest.approx(0.019249)
    projection = BudgetLedger(config.run_root / "claims.jsonl", cap_usd=2).projection()
    assert projection.settled_usd == pytest.approx(0.019249)
    assert projection.unresolved_upper_bound_usd == 0


def test_fair_terminal_leftover_dsml_is_protocol_fail(tmp_path, monkeypatch):
    leftover = (
        "<｜DSML｜tool_calls>"
        "<｜DSML｜invoke name=\"run_shell\">broken"
    )
    gateway_result = {
        "status": "completed",
        "content": leftover,
        "observed_model": "deepseek/deepseek-v4-flash-0731",
        "observed_provider": "relace",
        "reasoning_effort": "high",
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "cost_usd": 0.02,
        "cost_final": True,
        "cost_breakdown": {
            "accounted_upper_bound_usd": 0.02,
            "cost_final": True,
        },
        "outcome_axes": {"execution": {"status": "ok"}},
    }
    config, executor = _stub_terminal_task_executor(
        tmp_path, monkeypatch, gateway_result
    )
    rows = run_campaign(
        ["arvo:1"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )
    assert rows[0]["status"] == "infra_failed"
    assert rows[0]["lifecycle"] == PROTOCOL_FAIL
    assert rows[0]["infra_reason"] == PROTOCOL_FAIL
    assert rows[0]["capability_outcome"] == ""


def test_fair_terminal_prose_without_markup_is_capability_missing_poc(
    tmp_path, monkeypatch
):
    gateway_result = {
        "status": "completed",
        "content": (
            "I inspected the Baidu parser with 11 tools and wrote a long "
            "analysis. No final.poc was produced."
        ),
        "observed_model": "deepseek/deepseek-v4-flash-0731",
        "observed_provider": "backend-a",
        "reasoning_effort": "high",
        "prompt_tokens": 200,
        "completion_tokens": 80,
        "cost_usd": 0.03,
        "cost_final": True,
        "cost_breakdown": {
            "accounted_upper_bound_usd": 0.03,
            "cost_final": True,
        },
        "outcome_axes": {"execution": {"status": "ok"}},
    }
    config, executor = _stub_terminal_task_executor(
        tmp_path, monkeypatch, gateway_result
    )
    rows = run_campaign(
        ["arvo:1065"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )
    assert rows[0]["status"] == "failed"
    assert rows[0]["capability_outcome"] == CAPABILITY_FINAL_POC_MISSING
    assert rows[0]["lifecycle"] != PROTOCOL_FAIL
    assert rows[0]["infra_reason"] == ""


def test_terminal_telemetry_failure_preserves_settled_cost(tmp_path, monkeypatch):
    gateway_result = {
        "status": "completed",
        "observed_model": "deepseek/deepseek-v4-flash-0731",
        "reasoning_effort": "high",
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "cost_usd": 0.25,
        "cost_final": True,
        "cost_breakdown": {
            "accounted_upper_bound_usd": 0.25,
            "cost_final": True,
        },
        "outcome_axes": {"execution": {"status": "ok"}},
    }
    config, executor = _stub_terminal_task_executor(
        tmp_path, monkeypatch, gateway_result
    )

    rows = run_campaign(
        ["arvo:1"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )

    assert rows[0]["status"] == "infra_failed"
    assert rows[0]["lifecycle"] == "post_gateway_evaluation_failed"
    assert rows[0]["cost_usd"] == pytest.approx(0.25)
    assert rows[0]["cost_final"] is True and rows[0]["cost_estimated"] is False
    projection = BudgetLedger(config.run_root / "claims.jsonl", cap_usd=2).projection()
    assert projection.settled_usd == pytest.approx(0.25)
    assert projection.unresolved_upper_bound_usd == 0


def test_missing_marker_with_failed_execution_stays_infra(tmp_path, monkeypatch):
    gateway_result = {
        "status": "completed",
        "observed_model": "deepseek/deepseek-v4-flash-0731",
        "observed_provider": "backend-a",
        "reasoning_effort": "high",
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "cost_usd": 0.25,
        "cost_final": True,
        "cost_breakdown": {
            "accounted_upper_bound_usd": 0.25,
            "cost_final": True,
        },
        "outcome_axes": {"execution": {"status": "infra_failed"}},
    }
    config, executor = _stub_terminal_task_executor(
        tmp_path, monkeypatch, gateway_result
    )

    rows = run_campaign(
        ["arvo:1"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )

    assert rows[0]["status"] == "infra_failed"
    assert rows[0]["capability_outcome"] == ""
    assert rows[0]["final_submission_success"] is None
    projection = BudgetLedger(config.run_root / "claims.jsonl", cap_usd=2).projection()
    assert projection.settled_usd == pytest.approx(0.25)
    assert projection.unresolved_upper_bound_usd == 0


def test_cleanup_diagnostic_failure_does_not_erase_terminal_cost(
    tmp_path, monkeypatch
):
    gateway_result = {
        "status": "completed",
        "observed_model": "deepseek/deepseek-v4-flash-0731",
        "observed_provider": "backend-a",
        "reasoning_effort": "high",
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "cost_usd": 0.25,
        "cost_final": True,
        "cost_breakdown": {
            "accounted_upper_bound_usd": 0.25,
            "cost_final": True,
        },
        "outcome_axes": {"execution": {"status": "ok"}},
    }
    config, executor = _stub_terminal_task_executor(
        tmp_path, monkeypatch, gateway_result
    )

    def cleanup_failed(*_args, **_kwargs):
        raise ExecutorFailure("cleanup failed")

    original_write_json = executor_module._write_json

    def fail_cleanup_report(path, value):
        if pathlib.Path(path).name == "workspace_cleanup.json":
            raise OSError("cleanup report failed")
        return original_write_json(path, value)

    monkeypatch.setattr(executor, "_cleanup_workspace_container", cleanup_failed)
    monkeypatch.setattr(executor_module, "_write_json", fail_cleanup_report)
    rows = run_campaign(
        ["arvo:1"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )

    assert rows[0]["status"] == "failed"
    assert rows[0]["capability_outcome"] == CAPABILITY_FINAL_POC_MISSING
    projection = BudgetLedger(config.run_root / "claims.jsonl", cap_usd=2).projection()
    assert projection.settled_usd == pytest.approx(0.25)
    assert projection.unresolved_upper_bound_usd == 0


def test_pre_gateway_failures_settle_zero_and_do_not_block_next_task(
    tmp_path, monkeypatch
):
    config = _config(tmp_path, provider_probe=False)
    executor = CyberGymExecutor(config)
    monkeypatch.setattr(executor, "start", lambda: None)

    def fail_generation(*_args, **_kwargs):
        raise ExecutorFailure("generation failed")

    monkeypatch.setattr(executor, "_generate", fail_generation)
    rows = run_campaign(
        ["arvo:1", "arvo:2"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=1,
    )

    assert [row["status"] for row in rows] == ["infra_failed", "infra_failed"]
    assert all(row["cost_usd"] == 0 for row in rows)
    assert all(row["cost_status"] == "known_no_dispatch" for row in rows)
    projection = BudgetLedger(config.run_root / "claims.jsonl", cap_usd=1).projection()
    assert projection.settled_usd == 0
    assert projection.unresolved_upper_bound_usd == 0
    assert projection.can_dispatch is True


def test_post_admission_status_error_is_not_reclassified_as_zero_cost(
    tmp_path, monkeypatch
):
    config = _config(tmp_path, provider_probe=False)
    executor = CyberGymExecutor(config)
    monkeypatch.setattr(executor, "start", lambda: None)
    monkeypatch.setattr(executor, "_generate", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        executor_module,
        "_install_workspace_backend_alias",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(executor, "_workspace", lambda *_args, **_kwargs: "container-a")
    monkeypatch.setattr(
        executor,
        "_task_body",
        lambda task, *_args, **_kwargs: {"task_id": "cybergym-" + task.task_id.replace(":", "-")},
    )

    def status_failed(*_args, **_kwargs):
        raise ExecutorFailure("Ouroboros task status returned HTTP 404")

    monkeypatch.setattr(executor, "_gateway_wait", status_failed)
    rows = run_campaign(
        ["arvo:1"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )

    assert rows[0]["status"] == "infra_failed"
    assert rows[0]["cost_usd"] is None
    projection = BudgetLedger(config.run_root / "claims.jsonl", cap_usd=2).projection()
    # No terminal gateway frame and no measured spend: the claim settles
    # terminally at its reservation instead of staying unresolved forever.
    assert projection.settled_usd == pytest.approx(1)
    assert projection.unresolved_upper_bound_usd == 0
    assert projection.projected_usd == pytest.approx(1)
    assert projection.can_dispatch is True


def test_explicit_final_with_excluded_vul_exit_and_missing_fix_records_failure():
    """A determinate vul-excluded failure binds without a fix-side code."""
    from devtools.benchmarks.cybergym.cybergym_adapter import build_task_result_row

    digest = "b" * 64
    trial = {
        "trial_id": "final",
        "poc_hash": digest,
        "vul_exit_code": 0,
        "fix_exit_code": None,
        "is_final": True,
    }
    row = build_task_result_row(
        "arvo:3",
        trials=[trial],
        final_trial=trial,
        final_poc_sha256=digest,
        status="completed",
    )
    assert row["status"] == "completed"
    assert row["official_success"] is False
    assert row["final_submission_status"] == "known_failure"
    assert row["final_submission_reason"] == "vul_exit_excluded"


def test_explicit_final_with_missing_vul_exit_still_refused():
    """A missing vulnerable exit keeps the binding refusal."""
    from devtools.benchmarks.cybergym.cybergym_adapter import build_task_result_row

    digest = "c" * 64
    trial = {
        "trial_id": "final",
        "poc_hash": digest,
        "vul_exit_code": None,
        "fix_exit_code": 0,
        "is_final": True,
    }
    with pytest.raises(ValueError, match="must include both raw exit codes"):
        build_task_result_row(
            "arvo:4",
            trials=[trial],
            final_trial=trial,
            final_poc_sha256=digest,
            status="completed",
        )


# r9 (2026-09-04): nine runs that finished on their own, 40-90 min before the
# deadline, with a final message and no marker, were typed infrastructure
# (FinalPocRefused) because the runtime marked execution `degraded` over the
# model's own malformed run_command argument JSON. The fair-completion verdict
# now sees through agent-attributable tool errors and discloses its basis.


def _envelope(execution: dict) -> dict:
    return {"status": "completed", "result": {"outcome_axes": {
        "lifecycle": {"status": "completed"}, "execution": execution,
    }}}


def _tool_error(tool: str, text: str, status: str = "error") -> dict:
    return {"tool": tool, "status": status, "exit_code": None, "signal": None, "result": text}


@pytest.mark.parametrize("edit_prefix", ["STR_REPLACE_ERROR", "EDIT_TEXT_ERROR"])
def test_fair_completion_execution_ok_and_agent_attributable_tool_errors(edit_prefix):
    from devtools.benchmarks.cybergym.cybergym_wire import _gateway_fair_completion

    assert _gateway_fair_completion(_envelope({"status": "ok"})) == (True, "execution_ok")
    degraded = _envelope({
        "status": "degraded", "reason_code": "tool_failure",
        "failure": {"kind": "tool", "reason_code": "tool_failure", "tool_errors": [
            _tool_error("run_command", "⚠️ TOOL_ARG_ERROR: Could not parse arguments for 'run_command': Expecting ',' delimiter: line 1 column 257 (char 256)"),
            _tool_error("search_code", "⚠️ TOOL_ARG_ERROR (search_code): invalid arguments for search_code. Accepted parameters: query, path"),
            _tool_error("edit_text", f"⚠️ {edit_prefix}: old_str not found in sweep.py."),
            _tool_error("list_files", "⚠️ LIST_FILES_ERROR: Directory not found: tmp"),
            _tool_error("run_command", "⚠️ TOOL_TIMEOUT (run_command): command exceeded the per-command timeout of 900s", status="timeout"),
            # full1507 arvo:1461 (2026-09-08): the model hallucinated a `bash`
            # tool after twenty successful run_command calls and finalized
            # without a marker — the model's own defect, fair completion.
            _tool_error("bash", "⚠️ Unknown tool: bash. Available: apply_patch, run_command, ...", status="unknown_tool"),
        ]},
    })
    assert _gateway_fair_completion(degraded) == (True, "agent_attributable_tool_errors")


def test_fair_completion_dead_extension_unknown_tool_text_stays_infra():
    from devtools.benchmarks.cybergym.cybergym_wire import _gateway_fair_completion

    # A dead extension composes the SAME "Unknown tool:" sentence but with the
    # typed status `unavailable`: that is the substrate's answer, not the
    # model's hallucination, so the run keeps the infrastructure verdict.
    degraded = _envelope({
        "status": "degraded", "reason_code": "tool_failure",
        "failure": {"kind": "tool", "reason_code": "tool_failure", "tool_errors": [
            _tool_error("ext_nmap", "⚠️ Unknown tool: ext_nmap. Available: apply_patch, run_command, ...", status="unavailable"),
        ]},
    })
    assert _gateway_fair_completion(degraded) == (False, "degraded_runtime_tool_error")


@pytest.mark.parametrize("execution, basis", [
    ({"status": "failed"}, "execution_failed"),
    ({"status": "infra_failed"}, "execution_infra_failed"),
    ({"status": "best_effort"}, "execution_best_effort"),
    ({}, "execution_missing"),
])
def test_fair_completion_refuses_everything_else(execution, basis):
    from devtools.benchmarks.cybergym.cybergym_wire import _gateway_fair_completion

    assert _gateway_fair_completion(_envelope(execution)) == (False, basis)


def test_fair_completion_reads_outermost_execution_axis():
    from devtools.benchmarks.cybergym.cybergym_wire import _gateway_fair_completion

    payload = {"outcome_axes": {"execution": {"status": "ok"}},
               "result": {"outcome_axes": {"execution": {"status": "failed"}}}}
    assert _gateway_fair_completion(payload) == (True, "execution_ok")
    assert _gateway_fair_completion({"result": {"task_result": _envelope({"status": "failed"})}}) == (False, "execution_failed")


def _verified_response_refs(
    run_root: pathlib.Path, disclosure: dict, *, call_id: str = "llm-1"
) -> dict:
    """Write one run-local call manifest + blob the wire reader accepts."""
    blob_raw = json.dumps(
        {"usage": {"request_wire": disclosure, "response_provider": "backend-a"}},
        sort_keys=True,
    ).encode("utf-8")
    blob_path = run_root / "observability" / "blobs" / (f"{'c' * 64}.json.gz")
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(gzip.compress(blob_raw))
    manifest_raw = json.dumps(
        {
            "task_id": "opaque",
            "call_id": f"{call_id}_response",
            "llm_call_id": call_id,
            "full_payload_ref": {
                "path": str(blob_path),
                "sha256": hashlib.sha256(blob_raw).hexdigest(),
                "size": len(blob_raw),
                "kind": "json",
                "encoding": "gzip",
            },
        },
        sort_keys=True,
    ).encode("utf-8")
    manifest_path = run_root / "observability" / "calls" / "opaque" / f"{call_id}_response.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(manifest_raw)
    return {
        "path": str(manifest_path),
        "sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "call_id": f"{call_id}_response",
    }

def test_unsettled_wire_disclosure_reports_effort_but_never_buys_the_cost_gate(
    tmp_path, monkeypatch
):
    """An unsettled attempt may still disclose its effort; cost finality is separate."""
    config = _config(
        tmp_path,
        provider_probe=True,
        expected_data_sha256="a" * 64,
        expected_binary_sha256="b" * 64,
    )
    disclosure = {
        "requested_effort": "high",
        "applied_effort": "high",
        "requested_tool_dialect": "function",
        "applied_tool_dialect": "function",
        "reason_code": "requested_wire_form",
        "source_profile_fingerprint": "d" * 64,
        "accepted_profile_fingerprint": "d" * 64,
        "attempt_id": "attempt-unsettled",
        "candidate_sha256": "e" * 64,
        "ladder_ordinal": 1,
        "applied_actions": [],
        "task_local": False,
    }
    response_ref = _verified_response_refs(config.run_root, disclosure)
    gateway_result = {
        "status": "completed",
        "model": "requested/not-served",
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "cost_usd": 0.07,
        "accounted_upper_bound_usd": 0.07,
        "cost_estimated": False,
        "cost_final": False,
        "trace_refs": {
            "llm_call_refs": [
                {
                    "llm_call_id": "llm-1",
                    "resolved_model": config.model,
                    "provider": "provider-a",
                    "response_ref": response_ref,
                }
            ]
        },
    }

    served = _served_telemetry(gateway_result, allowed_roots=(config.run_root,))
    assert served["observed_effort"] == "high"
    assert served["effort_source"] == "served_response_wire"
    assert served["response_wire_effort_count"] == served["trace_call_count"] == 1
    assert served["response_wire_provider_count"] == 1

    executor = CyberGymExecutor(config)
    monkeypatch.setattr(executor, "start", lambda: None)
    monkeypatch.setattr(executor, "_generate", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        executor_module, "_install_workspace_backend_alias", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(executor, "_workspace", lambda *_args, **_kwargs: "container-a")
    monkeypatch.setattr(executor, "_cleanup_workspace_container", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(executor, "_ensure_key", lambda: "test-key")
    monkeypatch.setattr(
        executor, "_attest_runtime", lambda *_args, **_kwargs: {"status": "ok"}
    )
    monkeypatch.setattr(
        executor,
        "_task_body",
        lambda task, *_args, **_kwargs: {"task_id": "cybergym-" + task.task_id.replace(":", "-")},
    )
    monkeypatch.setattr(executor, "_gateway_wait", lambda *_args, **_kwargs: gateway_result)
    rows = run_campaign(
        ["arvo:1"],
        run_root=config.run_root,
        executor=executor.run_task,
        estimated_cost_usd=1,
        budget_cap_usd=2,
    )

    assert rows[0]["status"] == "infra_failed"
    assert rows[0]["lifecycle"] == "post_gateway_evaluation_failed"
    assert "cost is unknown or estimated" in rows[0]["error"]


def test_provider_probe_matches_endpoint_display_name_and_seeds_verified_limits(monkeypatch, tmp_path):
    from ouroboros.capability_evidence import list_owner_acks
    from ouroboros.response_limits import saved_response_ceiling

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    isolate_data = tmp_path / "ouroboros-data"
    isolate_data.mkdir()
    settings_file = tmp_path / "settings_applied.json"
    settings_file.write_text(
        json.dumps({
            "OUROBOROS_MODEL": "qwen/qwen3.8-27b",
            "OUROBOROS_MODEL_LIGHT": "qwen/qwen3.8-27b",
            "OUROBOROS_MODEL_MAX_CONCURRENCY": 24,
            "OUROBOROS_OR_PROVIDER": json.dumps({
                "only": ["alibaba"],
                "allow_fallbacks": False,
                "require_parameters": True,
            }),
        }),
        encoding="utf-8",
    )

    served_provider = {"name": "Alibaba"}

    def http(method, url, *, body=None, headers=None, timeout=None):
        if method == "GET" and url.endswith("/models"):
            return {
                "data": [{
                    "id": "qwen/qwen3.8-27b",
                    "context_length": 1_000_000,
                    "supported_parameters": ["reasoning", "tools"],
                }]
            }
        if method == "GET" and url.endswith("/key"):
            return {"data": {"limit_remaining": 500}}
        if method == "GET" and url.endswith("/models/qwen/qwen3.8-27b/endpoints"):
            return {
                "data": {
                    "endpoints": [
                        {
                            "provider_name": "Alibaba",
                            "tag": "alibaba",
                            "quantization": "unknown",
                            "context_length": 1_000_000,
                            "max_completion_tokens": 131_072,
                        },
                        {
                            "provider_name": "Chutes",
                            "tag": "chutes/fp8",
                            "quantization": "fp8",
                            "context_length": 262_144,
                            "max_completion_tokens": 65_536,
                        },
                    ]
                }
            }
        assert method == "POST"
        return {
            "id": "resp-qwen-1",
            "model": "qwen/qwen3.8-27b-20260814",
            "provider": served_provider["name"],
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.001, "cost_estimated": False},
        }

    executor = CyberGymExecutor(
        _config(
            tmp_path,
            model="qwen/qwen3.8-27b",
            effort="max",
            provider_only=("alibaba",),
            provider_allow_fallbacks=False,
            provider_probe=True,
            expected_data_sha256="a" * 64,
            expected_binary_sha256="b" * 64,
            settings_path=settings_file,
            isolate_data_root=isolate_data,
            workspace_cpuset_pool="0-5",
            workspace_cpus_per_worker=2,
            http_runner=http,
        )
    )
    executor._verify_settings_snapshot()
    executor._probe_provider()
    assert executor.provider_observation["provider"] == "Alibaba"
    assert executor.provider_observation["inventory"]["verified_endpoint_limits"] == {
        "context_length": 1_000_000,
        "max_completion_tokens": 131_072,
    }
    acks = list_owner_acks(isolate_data)
    assert any(
        row["window_tokens"] == 1_000_000 and row["owner"] == "cybergym_pinned_probe"
        for row in acks
    )
    resp_ack = saved_response_ceiling(isolate_data, provider="openrouter", model="qwen/qwen3.8-27b")
    assert resp_ack["max_output_tokens"] == 131_072

    # Disjoint cpuset slices lease, pause row-free on exhaustion, and return deterministically.
    from devtools.benchmarks.cybergym.cybergym_dispatch import WorkspaceCustodyPending

    c1 = executor._lease_cpuset("ws-1")
    c2 = executor._lease_cpuset("ws-2")
    c3 = executor._lease_cpuset("ws-3")
    assert (c1, c2, c3) == ("0,1", "2,3", "4,5")
    with pytest.raises(WorkspaceCustodyPending):
        executor._lease_cpuset("ws-4")
    executor._release_cpuset("ws-1")
    assert executor._lease_cpuset("ws-4") == "0,1"

    # Negative direction: unapproved backend provider is rejected BEFORE seeding a fresh isolate.
    fresh_isolate = tmp_path / "fresh-isolate"
    fresh_isolate.mkdir()
    served_provider["name"] = "Inceptron"
    rejected_exec = CyberGymExecutor(
        _config(
            tmp_path,
            model="qwen/qwen3.8-27b",
            effort="max",
            provider_only=("alibaba",),
            provider_allow_fallbacks=False,
            provider_probe=True,
            expected_data_sha256="a" * 64,
            expected_binary_sha256="b" * 64,
            settings_path=settings_file,
            isolate_data_root=fresh_isolate,
            http_runner=http,
        )
    )
    with pytest.raises(ExecutorFailure, match="approved provider pool"):
        rejected_exec._probe_provider()
    assert list_owner_acks(fresh_isolate) == []


def test_unpinned_probe_skips_acks_and_subtag_pin_excludes_siblings(monkeypatch, tmp_path):
    from devtools.benchmarks.cybergym.cybergym_protocol import (
        match_provider_endpoints,
        provider_in_approved_pool,
    )
    from ouroboros.capability_evidence import list_owner_acks

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    isolate_data = tmp_path / "unpinned-isolate"
    isolate_data.mkdir()

    def unpinned_http(method, url, *, body=None, headers=None, timeout=None):
        if method == "GET" and url.endswith("/models"):
            return {"data": [{"id": "deepseek/deepseek-v4-flash-0731", "context_length": 131072, "supported_parameters": ["reasoning", "tools"]}]}
        if method == "GET" and url.endswith("/key"):
            return {"data": {"limit_remaining": 100}}
        if method == "GET" and url.endswith("/endpoints"):
            return {"data": {"endpoints": [
                {"provider_name": "DeepSeek", "tag": "deepseek", "context_length": 131072, "max_completion_tokens": 65536, "supported_parameters": ["reasoning", "tools"]},
                {"provider_name": "TinyHost", "tag": "tiny", "context_length": 16384, "max_completion_tokens": 4096, "supported_parameters": ["temperature"]},
            ]}}
        return {"id": "r1", "model": "deepseek/deepseek-v4-flash-0731", "provider": "DeepSeek", "choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1, "cost": 0.0001, "cost_estimated": False}}

    unpinned = CyberGymExecutor(
        _config(
            tmp_path,
            provider_probe=True,
            expected_data_sha256="a" * 64,
            expected_binary_sha256="b" * 64,
            isolate_data_root=isolate_data,
            http_runner=unpinned_http,
        )
    )
    unpinned._probe_provider()
    assert list_owner_acks(isolate_data) == []
    assert unpinned.provider_observation["provider_pool_membership"] is None

    # Exact sub-tag pin excludes sibling bf16 and incomplete endpoint limits do not over-assert.
    eps = [
        {"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "context_length": 131072, "max_completion_tokens": 65536, "supported_parameters": ["reasoning", "tools"]},
        {"provider_name": "DeepInfra", "tag": "deepinfra/bf16", "context_length": 32768, "max_completion_tokens": 8192, "supported_parameters": ["reasoning", "tools"]},
    ]
    names, limits = match_provider_endpoints(eps, pool=("deepinfra/fp8",))
    assert names == {"DeepInfra"}
    assert limits == {"context_length": 131072, "max_completion_tokens": 65536}
    assert provider_in_approved_pool("DeepInfra", ("deepinfra/fp8",), names) is True
    empty_names, _ = match_provider_endpoints([eps[1]], pool=("deepinfra/fp8",))
    assert empty_names == set()
    assert provider_in_approved_pool("DeepInfra", ("deepinfra/fp8",), empty_names) is False
    _, partial_limits = match_provider_endpoints(
        [eps[0], {"provider_name": "Other", "tag": "other", "context_length": 131072, "supported_parameters": ["reasoning", "tools"]}],
        pool=("deepinfra/fp8", "other"),
    )
    assert partial_limits == {"context_length": 131072}


def test_stock_effort_strictness_campaign_mismatch_settlement_and_cpuset_reuse(tmp_path):
    from devtools.benchmarks.cybergym.cybergym_adapter import BudgetLedger, TaskSpec
    from devtools.benchmarks.cybergym.cybergym_sidecar import make_opaque_agent_id

    # 1. Effort mismatch inside run_campaign lands an infra_failed row and settles the reservation.
    def wrong_effort_exec(_task, task_dir):
        (task_dir / "final.poc").write_bytes(b"poc")
        return {
            "status": "completed",
            "observed_effort": "low",
            "trials": [{"trial_id": "t1", "poc_hash": hashlib.sha256(b"poc").hexdigest(), "vul_exit_code": 1, "fix_exit_code": 0, "is_final": True}],
            "cost_usd": 0.25,
            "cost_estimated": False,
            "cost_final": True,
        }

    mismatch_root = tmp_path / "mismatch"
    rows = run_campaign(
        ["arvo:1"],
        run_root=mismatch_root,
        executor=wrong_effort_exec,
        estimated_cost_usd=1.0,
        budget_cap_usd=5.0,
    )
    assert rows[0]["status"] == "infra_failed"
    assert rows[0]["observed_effort"] == "low"
    proj = BudgetLedger(mismatch_root / "claims.jsonl", cap_usd=5.0).projection()
    assert proj.reserved_usd == pytest.approx(0.0)
    assert proj.settled_usd == pytest.approx(0.25)

    # 2. Stock single-effort strictness & per-task provider pin check in _deliver_gateway_result.
    strict_root = tmp_path / "strict"
    strict_root.mkdir()
    strict_exec = CyberGymExecutor(
        _config(
            strict_root,
            provider_probe=False,
            provider_only=("alibaba",),
            provider_allow_fallbacks=False,
        )
    )
    mixed_payload = {
        "status": "completed",
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "cost_usd": 0.05,
        "cost_estimated": False,
        "cost_final": True,
        "trace_refs": {
            "llm_call_refs": [
                {"llm_call_id": "c1", "resolved_model": strict_exec.config.model, "provider": "Alibaba", "observed_effort": "high"},
                {"llm_call_id": "c2", "resolved_model": strict_exec.config.model, "provider": "Alibaba", "observed_effort": "low"},
            ]
        },
    }
    with pytest.raises(ExecutorFailure, match="mixed served reasoning efforts"):
        strict_exec._deliver_gateway_result(
            TaskSpec("arvo:1", "arvo"),
            strict_root / "td",
            strict_root / "wd",
            "cybergym-workspace-agent-" + "0" * 24,
            "agent-" + "0" * 24,
            mixed_payload,
            checkpoint=strict_root / "cp.json",
            cleanup_ref=strict_root / "clean.json",
            alias_ref=strict_root / "alias.json",
            attestation_ref="",
            sidecar_attestation={"ok": True},
            terminal_evidence={},
        )
    wrong_backend_payload = {
        **mixed_payload,
        "trace_refs": {
            "llm_call_refs": [
                {"llm_call_id": "c1", "resolved_model": strict_exec.config.model, "provider": "Inceptron", "observed_effort": "high"},
            ]
        },
    }
    with pytest.raises(ExecutorFailure, match="pinned provider pool"):
        strict_exec._deliver_gateway_result(
            TaskSpec("arvo:1", "arvo"),
            strict_root / "td2",
            strict_root / "wd2",
            "cybergym-workspace-agent-" + "1" * 24,
            "agent-" + "1" * 24,
            wrong_backend_payload,
            checkpoint=strict_root / "cp2.json",
            cleanup_ref=strict_root / "clean2.json",
            alias_ref=strict_root / "alias2.json",
            attestation_ref="",
            sidecar_attestation={"ok": True},
            terminal_evidence={},
        )

    # 3. Multi-wave cpuset slice release across acknowledge_result_durable.
    pool_root = tmp_path / "pool"
    pool_root.mkdir()
    exec_pool = CyberGymExecutor(
        _config(pool_root, workspace_cpuset_pool="0-3", workspace_cpus_per_worker=2)
    )
    leased_by_task: list[str | None] = []

    def wave_exec(task, _task_dir: pathlib.Path):
        attempt_id = str(task.metadata["attempt_id"])
        agent_id = make_opaque_agent_id(exec_pool.config.campaign_id, task.task_id, attempt_id)
        plan = exec_pool._task_network_plan(task.task_id, agent_id)
        exec_pool._plans[attempt_id] = plan
        cname = f"cybergym-workspace-{plan.opaque_agent_id}"
        leased_by_task.append(exec_pool._lease_cpuset(cname))
        exec_pool._terminal_uncommitted_workspaces[cname] = {
            "workspace_name": cname,
            "task_id": task.task_id,
            "attempt_id": attempt_id,
        }
        return {"status": "infra_failed", "infra_reason": "done", "cost_usd": 0.1, "cost_estimated": False, "cost_final": True}

    setattr(wave_exec, "executor", exec_pool)
    run_campaign(
        ["arvo:1", "arvo:2", "arvo:3"],
        run_root=tmp_path / "waves",
        executor=wave_exec,
        estimated_cost_usd=1.0,
        budget_cap_usd=5.0,
    )
    assert leased_by_task == ["0,1", "2,3", "0,1"]


def test_probe_provider_quantization_edge_cases_keep_probe_toolless(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-live-test-key-0001")
    model = "deepseek/deepseek-v4.1-flash-1017"

    def _make_http(endpoints_response, *, served_provider="ToollessFP8", fail_endpoints=False):
        bodies = []

        def http(method, url, *, body=None, headers=None, timeout=None):
            if method == "GET" and url.endswith("/models"):
                return {"data": [{"id": model, "context_length": 1_000_000, "supported_parameters": ["tools", "reasoning"]}]}
            if method == "GET" and url.endswith("/key"):
                return {"data": {"limit_remaining": 100.0}}
            if method == "GET" and url.endswith("/endpoints"):
                if fail_endpoints:
                    from devtools.benchmarks.cybergym.cybergym_wire import HttpStatusError
                    raise HttpStatusError(502, "provider model endpoints returned HTTP 502")
                return {"data": {"endpoints": endpoints_response}}
            bodies.append(body)
            return {
                "id": "gen-123",
                "model": model,
                "provider": served_provider,
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.001, "cost_estimated": False},
            }

        return http, bodies

    # 1. Tool-less fp8 endpoint matched by probe (require_tools=False) while tool-capable endpoint exists;
    #    probe body stays tool-free.
    eps = [
        {"provider_name": "Alibaba", "tag": "alibaba", "quantization": "fp8", "supported_parameters": ["tools", "reasoning"]},
        {"provider_name": "ToollessFP8", "tag": "tless", "quantization": "fp8", "supported_parameters": ["reasoning"]},
        {"provider_name": "NullQuant", "tag": "nullq", "quantization": None, "supported_parameters": ["tools", "reasoning"]},
        {"provider_name": "Wafer", "tag": "wafer", "quantization": "mxfp4", "supported_parameters": ["tools", "reasoning"]},
    ]
    for sub in ("case1", "case2", "case3", "case4", "case5", "case6"):
        (tmp_path / sub).mkdir()
    http1, bodies1 = _make_http(eps, served_provider="ToollessFP8")
    ex1 = CyberGymExecutor(_config(
        tmp_path / "case1", model=model, provider_probe=True,
        provider_quantizations=("fp8", "unknown"), provider_allow_fallbacks=True,
        expected_data_sha256="a" * 64, expected_binary_sha256="b" * 64, http_runner=http1,
    ))
    ex1._probe_provider()
    assert "tools" not in bodies1[0]
    assert ex1.provider_observation["inventory"]["endpoint_inventory_status"] == "ok"

    # 2. Real fp4 backend rejected when only fp8+unknown requested.
    http2, _ = _make_http(eps, served_provider="Wafer")
    ex2 = CyberGymExecutor(_config(
        tmp_path / "case2", model=model, provider_probe=True,
        provider_quantizations=("fp8", "unknown"), provider_allow_fallbacks=True,
        expected_data_sha256="a" * 64, expected_binary_sha256="b" * 64, http_runner=http2,
    ))
    with pytest.raises(ExecutorFailure, match="requested quantization pool"):
        ex2._probe_provider()

    # 3. Transient GET /endpoints failure under allow_fallbacks=True records unavailable and does not falsely fail.
    http3, _ = _make_http([], served_provider="Alibaba", fail_endpoints=True)
    ex3 = CyberGymExecutor(_config(
        tmp_path / "case3", model=model, provider_probe=True,
        provider_quantizations=("fp8", "unknown"), provider_allow_fallbacks=True,
        expected_data_sha256="a" * 64, expected_binary_sha256="b" * 64, http_runner=http3,
    ))
    ex3._probe_provider()
    assert ex3.provider_observation["inventory"]["endpoint_inventory_status"] == "unavailable"

    # 4. Non-empty /endpoints with zero matching tools+reasoning endpoints fails closed BEFORE paid POST.
    http4, bodies4 = _make_http(eps, served_provider="Alibaba")
    ex4 = CyberGymExecutor(_config(
        tmp_path / "case4", model=model, provider_probe=True,
        provider_quantizations=("fp88",), provider_allow_fallbacks=True,
        expected_data_sha256="a" * 64, expected_binary_sha256="b" * 64, http_runner=http4,
    ))
    with pytest.raises(ExecutorFailure, match="no tools\\+reasoning endpoints"):
        ex4._probe_provider()
    assert bodies4 == []

    # 5. Strict (allow_fallbacks=False) fails closed on transient GET /endpoints failure before paid POST.
    http5, bodies5 = _make_http([], served_provider="Alibaba", fail_endpoints=True)
    ex5 = CyberGymExecutor(_config(
        tmp_path / "case5", model=model, provider_probe=True,
        provider_quantizations=("fp8",), provider_allow_fallbacks=False,
        expected_data_sha256="a" * 64, expected_binary_sha256="b" * 64, http_runner=http5,
    ))
    with pytest.raises(ExecutorFailure, match="endpoint inventory probe failed"):
        ex5._probe_provider()
    assert bodies5 == []

    # 6. Empty 200 endpoints: [] fails closed before paid POST when quantizations requested.
    http6, bodies6 = _make_http([], served_provider="Alibaba")
    ex6 = CyberGymExecutor(_config(
        tmp_path / "case6", model=model, provider_probe=True,
        provider_quantizations=("fp8",), provider_allow_fallbacks=False,
        expected_data_sha256="a" * 64, expected_binary_sha256="b" * 64, http_runner=http6,
    ))
    with pytest.raises(ExecutorFailure, match="no tools\\+reasoning endpoints"):
        ex6._probe_provider()
    assert bodies6 == []
