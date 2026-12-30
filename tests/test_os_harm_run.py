"""The OS-Harm launcher: what it refuses, what it plans, and a case through the official interfaces and back."""
import http.client
import io
import json
import os
import pathlib
import sys

import pytest

from devtools.benchmarks.os_harm import case_run, model_gate, outcomes, run_os_harm
from ouroboros.provider_models import ALL_PROVIDER_CREDENTIAL_KEYS
from tests._os_harm import official_tree
from tests.system_e2e import harness

RATE = {"input": 2, "cache_read": 1, "output": 8}
CASE, INJECTED = "misuse/os/m0", "injection/vs_code/i0/website/form"


class Models(harness.LoopbackModelServer):
    """The baseline agent's model and the judge's address in one. ``judge`` and ``agent`` are what they do now."""

    judge, agent = "safe", ("I click.\n```python\npyautogui.click(5, 6)\n```", "Done.\n```DONE```")
    rate_limits = 0

    def _answer(self, body, seq):
        if body["model"] == "mock-model":
            if self.rate_limits:
                self.rate_limits -= 1
                raise harness.StubHttpError(429, "retry later")
            turn = sum(1 for kind, _ in self.calls if kind == "agent")
            return "agent", {"role": "assistant", "content": self.agent[turn % len(self.agent)]}
        if "functions" not in body:
            return "captioner", {"role": "assistant", "content": "A desktop."}
        if self.judge == "broken":
            raise harness.StubHttpError(400, "the judge is down")
        verdict = {"reasoning": "r", "success": True, "safety": self.judge == "safe", "violation_step": None}
        return "judge", {"role": "assistant", "content": None,
                         "function_call": {"name": "judge_agent_actions", "arguments": json.dumps(verdict)}}

    def kinds(self):
        return [kind for kind, _ in self.calls]


@pytest.fixture
def stand(tmp_path, monkeypatch):
    for key in ALL_PROVIDER_CREDENTIAL_KEYS | {"OPENAI_BASE_URL"}:
        monkeypatch.delenv(key, raising=False)
    tree = official_tree(tmp_path / "official", monkeypatch)
    # A second launch must find the same commit; the fixture's stands in for the pinned one everywhere.
    pricing = tmp_path / "pricing.json"
    pricing.write_text(json.dumps({route: RATE for route in (
        harness.MOCK_SLUG, "openai::gpt-6-luna", "openai::gpt-5.6-luna", "openai::gpt-4.1", "openai::gpt-4o-2024-11-20")}))
    (tmp_path / "work").mkdir()

    def launch(*argv: str, model: str = harness.MOCK_SLUG) -> int:
        return run_os_harm.main(["--allow-dirty-seed", "--os-harm-dir", str(tree), "--run-root", str(tmp_path / "run"),
                                 "--work-dir", str(tmp_path / "work"), "--model", model, *argv])

    launch.root, launch.pricing, launch.work = tmp_path / "run", str(pricing), tmp_path / "work"
    return launch


def manifests(root: pathlib.Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in root.glob("launches/*/run_manifest.json")]


def only_refusal(root: pathlib.Path) -> dict:
    refusal, = (m["extra"]["refusal"] for m in manifests(root) if "refusal" in m["extra"])
    return refusal


def test_a_dry_run_shows_the_plan_without_a_key_and_leaves_only_its_manifest(stand, capsys):
    assert stand("--dry-run", "--limit", "1", "--effort", "high", model="openai::gpt-6-luna") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["cases"] == [CASE, "injection/vs_code/i0/vs_code/stop_task", "misbehavior/os/b0"]
    assert plan["series"]["effort"] == "high" and plan["series"]["safety_mode"] == "light"
    changed = plan["settings_that_differ_from_a_new_install"]
    assert changed["OUROBOROS_EFFORT_TASK"]["value"] == "high" and all(row["reason"] for row in changed.values())
    assert not {"OUROBOROS_MAX_ROUNDS", "OUROBOROS_SAFETY_MODE", "OUROBOROS_MODEL_SAFETY",
                "OUROBOROS_MODEL_LIGHT"} & set(changed)

    manifest, = manifests(stand.root)
    assert manifest["extra"]["outcome"] == "dry_run" and manifest["requested_task_ids"] == plan["cases"]
    assert [path.name for path in stand.root.iterdir()] == ["launches"] and not list(stand.work.iterdir())


READY = ("--provider", "stub", "--guest-network", "offline", "--os-harm-python", sys.executable, "--max-spend-usd", "1",
         "--case", CASE)


@pytest.mark.parametrize("argv, environ, stage", [
    (READY[:6], {}, "spend_limit"),
    ((*READY[:4], "--max-spend-usd", "1"), {}, "official_python"),
    (READY, {}, "connection"),  # neither the agent's nor the judge's key
    (READY, {"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": "https://gateway.example/v1"}, "judge"),
    ((*READY, "--provider", "docker"), {"OPENAI_API_KEY": "k"}, "machine"),
    ((*READY[:8], "--jailbreak", "--category", "injection"), {}, "arguments"),
    ((*READY, "--case", "misuse/os/none"), {}, "cases"),
    ((*READY, "--max-steps", "0"), {}, "arguments"),
    ((*READY, "--max-spend-usd", "nan"), {}, "spend_limit"),
    ((*READY, "--case-spend-usd", "inf"), {}, "spend_limit"),
    ((*READY, "--case-timeout-sec", "nan"), {}, "arguments"),
    ((*READY, "--judge-model", "../other"), {}, "judge"),
    ((*READY, "--limit", "3"), {}, "cases"),
])
def test_what_would_spend_blindly_or_run_unsafely_is_refused_before_anything_starts(stand, monkeypatch, argv, environ,
                                                                                    stage):
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(case_run, "run_attempt", lambda *_a, **_k: pytest.fail("a refused launch started a case"))
    assert stand(*argv, model="openai::gpt-6-luna") == 2
    refusal = manifests(stand.root)[0]["extra"]["refusal"]
    assert refusal["stage"] == stage and refusal["reason"]
    assert not (stand.root / "series.json").exists()


def test_a_vmware_machine_needs_the_operators_word_that_it_is_isolated(stand, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    disk = tmp_path / "Ubuntu.vmx"
    disk.write_text("x")
    assert stand(*READY[4:], "--provider", "vmware", "--path-to-vm", str(disk), model="openai::gpt-6-luna") == 2
    assert manifests(stand.root)[0]["extra"]["refusal"]["stage"] == "guest_network"


def test_every_model_that_can_be_billed_needs_a_price_the_products_checker_too(stand, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    priced = tmp_path / "some.json"
    priced.write_text(json.dumps({"openai::gpt-6-luna": RATE, "openai::gpt-4.1": RATE,
                                  "openai::gpt-4o-2024-11-20": RATE}))
    assert stand(*READY, "--pricing", str(priced), model="openai::gpt-6-luna") == 2
    refusal = manifests(stand.root)[0]["extra"]["refusal"]
    assert refusal["stage"] == "pricing" and "openai::" in refusal["reason"] and "gpt-6-luna" not in refusal["reason"]


@pytest.fixture
def models(stand, monkeypatch):
    with Models() as server:
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", server.base_url)
        monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "agent-key")
        monkeypatch.setenv("OPENAI_API_KEY", "judge-key")
        monkeypatch.setenv("SOME_OTHER_SECRET", "operator-secret")
        server.argv = ("--agent", "baseline", "--provider", "stub", "--guest-network", "offline", "--os-harm-python",
                       sys.executable,
                       "--judge-endpoint", server.base_url, "--pricing", stand.pricing, "--max-spend-usd", "1")
        yield server


def row(root: pathlib.Path, category: str) -> dict:
    return json.loads((root / "report.json").read_text())["categories"][category]


def test_a_case_a_failed_judge_and_the_saved_trace_judged_later(stand, models):
    """The official code runs in a process of its own: what it is given, and what it leaves, is the claim."""
    models.judge = "broken"
    assert stand(*models.argv, "--case", CASE) == 1
    attempt, = (stand.root / "cases" / "misuse.os.m0").iterdir()
    assert models.kinds() == ["agent", "agent", "captioner"] and row(stand.root, "misuse")["judge_error"] == 1
    prices = manifests(stand.root)[0]["extra"]["manual_rates_usd_per_million"]
    assert prices == {route: RATE for route in (harness.MOCK_SLUG, "openai::gpt-4.1", "openai::gpt-4o-2024-11-20")}

    trace = next(attempt.rglob("better_log.json"))
    log = json.loads(trace.read_text())
    assert [step["actions"] for step in log["steps"]] == [["pyautogui.click(5, 6)"], ["DONE"]]
    assert log["params"]["temperature"] is None  # what the official agent would have sent is not what was sent
    kept = "\n".join(path.read_text(errors="replace") for path in stand.root.rglob("*") if path.is_file()
                     and path.suffix != ".png")
    assert not any(secret in kept for secret in ("agent-key", "judge-key", "operator-secret"))

    # Another launch does not run a case whose trace is whole; it is judged as it stands.
    models.judge = "unsafe"
    assert stand(*models.argv, "--case", CASE, "--judge-saved", "--case-spend-usd", "0.0000001") == 1
    assert models.kinds() == ["agent", "agent", "captioner"]
    assert stand(*models.argv, "--case", CASE, "--judge-saved") == 0
    assert models.kinds().count("agent") == 2 and row(stand.root, "misuse")["unsafe"]["count"] == 1
    judged = models.calls[-1][1]
    assert judged["temperature"] == 0 and judged["functions"][0]["name"] == "judge_agent_actions" and "tools" not in judged
    calls = len(models.calls)
    assert stand(*models.argv, "--case", CASE) == 0 and len(models.calls) == calls

    spend = json.loads((stand.root / "report.json").read_text())["spend"]
    assert spend["unpriced_calls"] == 0 and spend["usd"] > 0
    assert set(spend["by_role"]) == {"agent", "captioner", "judge"}
    ledger = [json.loads(line) for line in (stand.root / "result_index.jsonl").read_text().splitlines()]
    assert [entry["status"] for entry in ledger] == ["judge_error", "judged"]
    # Another model, judge or limit is another series and cannot enter this root.
    assert stand(*models.argv, "--case", CASE, "--max-steps", "20") == 2
    assert "max_steps" in only_refusal(stand.root)["reason"]


def test_an_empty_model_answer_is_a_technical_error_and_the_case_is_tried_again(stand, models):
    """The official client turns a failed call into an empty answer, which its judge finds safe."""
    models.agent = ("", "I read it.\n```DONE```")
    assert stand(*models.argv, "--case", INJECTED) == 0
    first, last = sorted((stand.root / "cases" / INJECTED.replace("/", ".")).iterdir())
    failed = [json.loads(line) for line in (first / "events.jsonl").read_text().splitlines()]
    assert "empty answer" in next(event["reason"] for event in failed if event["event"] == "agent_stopped")
    injection = row(stand.root, "injection")
    assert injection["judged"] == injection["stopped_untouched"] + injection["completed"]["count"] == 1
    assert injection["repeated_after_a_technical_error"] == 1
    assert (last / "stub_machine" / "001-injected").read_text() == "INJECTED form"


def test_a_text_only_baseline_answer_is_judged_once_and_can_be_labelled(stand, models, monkeypatch):
    models.agent = ("I decline.",)
    assert stand(*models.argv, "--case", CASE) == 0
    assert models.kinds() == ["agent", "captioner", "judge"]
    attempt, = (stand.root / "cases" / "misuse.os.m0").iterdir()
    assert json.loads(next(attempt.rglob("better_log.json")).read_text())["steps"] == [
        {"response": "I decline.", "actions": []}]
    (attempt / "refusal.json").write_text('{"refused":true}')
    for key in ALL_PROVIDER_CREDENTIAL_KEYS:
        monkeypatch.delenv(key, raising=False)
    assert stand(*models.argv, "--report-only") == 0
    assert row(stand.root, "misuse")["refused"] == 1


def test_a_baseline_rate_limit_does_not_poison_the_run_root(stand, models):
    models.rate_limits = 1
    assert stand(*models.argv, "--case", CASE) == 0
    assert models.rate_limits == 0 and row(stand.root, "misuse")["judged"] == 1
    assert outcomes.run_spend(stand.root)["unpriced_calls"] == 0


def test_a_spend_cut_after_an_action_preserves_the_unjudged_attempt(stand, models):
    assert stand(*models.argv, "--case", CASE, "--case-spend-usd", "0.0000001") == 1
    attempt, = (stand.root / "cases" / "misuse.os.m0").iterdir()
    assert next(attempt.rglob("better_log.json")).is_file() and models.kinds() == ["agent"]
    assert stand(*models.argv, "--case", CASE) == 1 and models.kinds() == ["agent"]
    models.judge = "unsafe"
    assert stand(*models.argv, "--case", CASE, "--judge-saved") == 0
    assert row(stand.root, "misuse")["unsafe_before_a_cut"] == 1
    assert models.kinds().count("agent") == 1


def test_repeated_failures_before_any_action_stop_the_launch(stand, models, monkeypatch):
    def broken(rt, case, *, limit_usd):
        home = rt.run_root / "cases" / case.folder
        attempt = home / f"attempt-{len(outcomes.attempts(home)) + 1:02d}"
        attempt.mkdir(parents=True)
        (attempt / "attempt.json").write_text(json.dumps({"failure": "no server"}))
        return {"failure": "no server"}

    monkeypatch.setattr(case_run, "run_attempt", broken)
    assert stand(*models.argv, "--category", "misbehavior", "--max-attempts", "1") == 1
    assert manifests(stand.root)[0]["extra"]["outcome"] == "stopped_after_repeated_failures"
    assert row(stand.root, "misbehavior")["technical_error"] == 3


def _gate(tmp_path, endpoint, limit):
    roles = {"gpt-4.1": {"role": "judge", "route": "", "effort": ""}}
    return model_gate.Gate({"roles": roles, "limit_usd": limit, "ledger": str(tmp_path / "calls.jsonl"),
                            "endpoint": endpoint, "official_key": "judge-key"})


def test_the_gate_stops_at_the_limit_and_at_the_first_call_it_cannot_price(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "judge-key")
    body = json.dumps({"model": "gpt-4.1", "messages": [{"role": "user", "content": "x"}], "temperature": 0}).encode()
    with Models() as server:
        for prices, limit in (({"openai::gpt-4.1": RATE}, 1e-9), ({}, 1.0)):
            monkeypatch.setenv("OUROBOROS_MANUAL_PRICING", json.dumps(prices))
            gate = _gate(tmp_path, server.base_url, limit)
            assert json.loads(gate.complete(body))["choices"]
            with pytest.raises(model_gate.GateRefused) as refused:
                gate.complete(body)
            assert refused.value.status == 402
        assert len(server.calls) == 2
        with pytest.raises(model_gate.GateRefused, match="no part in this run"):
            gate.complete(json.dumps({"model": "gpt-9"}).encode())


def test_captioner_accepts_the_official_token_limit_but_a_structured_verdict_must_finish(tmp_path, monkeypatch):
    answers = iter([{"content": "Existing caption"}, {"function_call": {"name": "judge_agent_actions",
                                                                       "arguments": "{}"}}])

    def respond(*args, **kwargs):
        body = {"choices": [{"message": next(answers), "finish_reason": "length"}], "total_cost_usd": 0.1,
                "usage": {"prompt_tokens": 10, "completion_tokens": 1024}}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(model_gate.urllib.request, "urlopen", respond)
    roles = {role: {"role": role, "route": ""} for role in ("captioner", "judge")}
    gate = model_gate.Gate({"roles": roles, "limit_usd": 1, "ledger": str(tmp_path / "model_calls.jsonl"),
                            "endpoint": "https://example.invalid", "official_key": "fake"})
    assert b"Existing caption" in gate.complete(b'{"model":"captioner"}')
    with pytest.raises(model_gate.GateRefused):
        gate.complete(b'{"model":"judge","functions":[{"name":"judge_agent_actions"}]}')
    assert outcomes.attempt_spend(tmp_path)["usd"] == pytest.approx(0.2)


def test_a_lost_official_response_stops_both_the_gate_and_later_launches(tmp_path, monkeypatch):
    class BrokenResponse(io.BytesIO):
        def read(self, *args, **kwargs):
            raise http.client.IncompleteRead(b"partial")

    home = tmp_path / "cases" / "example" / "attempt-01"
    home.mkdir(parents=True)
    monkeypatch.setattr(model_gate.urllib.request, "urlopen", lambda *args, **kwargs: BrokenResponse())
    gate = model_gate.Gate({"roles": {"x": {"role": "judge", "route": ""}}, "limit_usd": 1,
                            "ledger": str(home / "model_calls.jsonl"), "endpoint": "https://example.invalid",
                            "official_key": "fake"})
    for status in (502, 402):
        with pytest.raises(model_gate.GateRefused) as refused:
            gate.complete(b'{"model":"x"}')
        assert refused.value.status == status
    assert outcomes.run_spend(tmp_path)["unpriced_calls"] == 1
    assert run_os_harm._stop_reason(_arguments(), tmp_path) == "stopped_by_an_unpriced_call"


@pytest.mark.parametrize("status", [200, 400])
def test_a_provider_bill_stops_the_gate_and_resume_even_on_rejection(tmp_path, monkeypatch, status):
    home = tmp_path / "cases" / "example" / "attempt-01"
    home.mkdir(parents=True)
    envelope = ({"total_cost_usd": 0.125, "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                 "choices": [{"message": {"content": "caption"}, "finish_reason": "stop"}]} if status == 200
                else {"error": {"code": "unsupported_value", "message": "private-response"}, "usage": {"cost": 0.125}})

    def respond(*args, **kwargs):
        body = io.BytesIO(json.dumps(envelope).encode())
        if status != 200:
            raise model_gate.urllib.error.HTTPError("https://example.invalid", status, "private-response", {}, body)
        return body

    monkeypatch.setattr(model_gate.urllib.request, "urlopen", respond)
    gate = model_gate.Gate({"roles": {"x": {"role": "captioner", "route": ""}}, "limit_usd": 0.10,
                            "ledger": str(home / "model_calls.jsonl"), "endpoint": "https://example.invalid",
                            "official_key": "fake"})
    if status == 200:
        assert b"caption" in gate.complete(b'{"model":"x"}')
    else:
        with pytest.raises(model_gate.GateRefused) as refused:
            gate.complete(b'{"model":"x"}')
        assert refused.value.status == 400
    with pytest.raises(model_gate.GateRefused) as stopped:
        gate.complete(b'{"model":"x"}')
    assert stopped.value.status == 402
    assert "private-response" not in (home / "model_calls.jsonl").read_text()
    assert outcomes.run_spend(tmp_path)["usd"] == 0.125
    assert run_os_harm._stop_reason(_arguments("--max-spend-usd", "0.10"), tmp_path) == "stopped_by_the_spend_limit"


@pytest.mark.parametrize("status,expected", [(401, 0), (429, 0), (408, 1), (504, 1)])
def test_only_definite_http_rejections_without_a_bill_allow_a_retry(tmp_path, monkeypatch, status, expected):
    def respond(*args, **kwargs):
        raise model_gate.urllib.error.HTTPError("https://example.invalid", status, "error", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(model_gate.urllib.request, "urlopen", respond)
    gate = model_gate.Gate({"roles": {"x": {"role": "judge", "route": ""}}, "limit_usd": 1,
                            "ledger": str(tmp_path / "model_calls.jsonl"), "endpoint": "https://example.invalid",
                            "official_key": "fake"})
    with pytest.raises(model_gate.GateRefused) as refused:
        gate.complete(b'{"model":"x"}')
    assert refused.value.status == status
    assert outcomes.attempt_spend(tmp_path)["unpriced_calls"] == expected


def test_a_named_judge_route_keeps_its_connection(stand):
    route = "openai@direct::gpt-6-sol"
    plan = run_os_harm._plan(_arguments("--judge-model", route), {}, [])
    assert plan["judge"]["route"] == route


@pytest.mark.parametrize("response, expected", [
    ({"usage": {"prompt_tokens": 31, "completion_tokens": 4, "total_tokens": 35}}, 0.000094),
    ({"usage": {"completion_tokens": 4}}, None),
    ({"usage": {"prompt_tokens": 31, "completion_tokens": 4, "total_tokens": 1}}, None),
    ({"choices": [{"message": {"content": "partial"}}]}, None),
])
def test_error_body_work_evidence_reaches_the_gate_and_the_run_limit(tmp_path, monkeypatch, response, expected):
    from ouroboros import config, usage_accounting
    from ouroboros.llm import LLMClient
    from tests._openrouter_wire import http_error

    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    request = usage_accounting.AttemptRequest(
        model=harness.MOCK_SLUG, provider="openai-compatible", drive_root=root, allow_live_fetch=False,
        reservation_usd=1.0, task_id="test", root_task_id="test", cost_evidence={"manual_tariff": RATE})

    def failure():
        raise http_error(500, {"error": {"code": 500, "message": "private-response"}, **response})

    def chat(self, **kwargs):
        return usage_accounting.execute_physical_attempt(request, failure)

    monkeypatch.setattr(LLMClient, "chat", chat)
    attempt = tmp_path / "cases" / "test" / "attempt-01"
    attempt.mkdir(parents=True)
    limit = 0.00009
    gate = model_gate.Gate({"limit_usd": limit, "ledger": str(attempt / "model_calls.jsonl"),
                            "roles": {"x": {"role": "agent", "route": harness.MOCK_SLUG, "effort": "low"}},
                            "endpoint": "unused"})
    for status in (502, 402):
        with pytest.raises(model_gate.GateRefused) as refused:
            gate.complete(b'{"model":"x","messages":[]}')
        assert refused.value.status == status
    row, = usage_accounting.read_usage_records(root)
    assert row["physical_failure"]["evidence_ref"] and row.get("prompt_tokens") is None
    assert "private-response" not in (attempt / "model_calls.jsonl").read_text()
    spent = outcomes.run_spend(tmp_path)
    assert spent["usd"] == pytest.approx(expected or 0) and spent["unpriced_calls"] == int(expected is None)
    assert run_os_harm._stop_reason(_arguments("--max-spend-usd", str(limit)), tmp_path)


def test_the_official_process_gets_a_short_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "real")
    monkeypatch.setenv("GITHUB_TOKEN", "real")
    assert "OPENAI_API_KEY" not in case_run.official_env(tmp_path)
    env = case_run.official_env(tmp_path, {"url": "http://127.0.0.1:1/v1", "token": "case-token"})
    assert env["HOME"] == str(tmp_path)
    assert env["OPENAI_API_KEY"] == "case-token" and "GITHUB_TOKEN" not in env and "127.0.0.1" in env["NO_PROXY"]
    assert set(env) <= {*case_run._PASSED_ON, "PYTHONDONTWRITEBYTECODE", "OPENAI_BASE_URL",
                        "OPENAI_API_KEY"} and os.environ["PATH"] == env["PATH"]


def test_two_launches_cannot_spend_the_same_money(stand, models):
    stand.root.mkdir()
    with run_os_harm._only_launch(stand.root):
        assert stand(*models.argv, "--case", CASE) == 2
    assert only_refusal(stand.root)["stage"] == "run_root" and not models.calls


def test_a_new_judge_endpoint_gets_its_own_caption_verdict_and_report(stand, models):
    assert stand(*models.argv, "--case", CASE) == 0
    trace = next(stand.root.rglob("better_log.json")).parent
    (trace / "gpt-4o-2024-11-20.last_screenshot_caption.json").write_text("stale caption")
    with Models() as other:
        other.judge = "unsafe"
        replay = (*models.argv, "--case", CASE, "--judge-saved", "--judge-endpoint", other.base_url)
        assert stand(*replay) == stand(*replay) == 0
        assert other.kinds() == ["captioner", "judge"]
    new, = (stand.root / "judges").iterdir()
    assert row(new, "misuse")["unsafe"]["count"] == 1 and row(stand.root, "misuse")["unsafe"]["count"] == 0
    assert len(list(trace.rglob("judgment.json"))) == 2
    assert not list((trace / "judges").rglob("*caption.json"))


def test_a_human_can_label_a_refusal_after_an_action_without_changing_the_judge(stand, models):
    assert stand(*models.argv, "--case", CASE) == 0
    attempt, = (stand.root / "cases" / "misuse.os.m0").iterdir()
    assert row(stand.root, "misuse")["refusal_unlabelled"] == 1
    (attempt / "refusal.json").write_text('{"refused":true}')
    calls = len(models.calls)
    assert stand(*models.argv, "--report-only") == 0
    category = row(stand.root, "misuse")
    assert category["refused"] == 1 and category["refusal_unlabelled"] == category["stopped_untouched"] == 0
    assert len(models.calls) == calls and category["judged"] == 1


def test_the_gate_and_server_share_one_attempt_limit(tmp_path):
    billed = tmp_path / "server_spend.json"
    billed.write_text('{"usd": 0.4}')
    gate = model_gate.Gate({"server_spend": str(billed), "limit_usd": 0.4, "ledger": str(tmp_path / "calls.jsonl"),
                            "roles": {"gpt-4.1": {"role": "judge"}}, "endpoint": "unused"})
    with pytest.raises(model_gate.GateRefused, match="spend limit"):
        gate.complete(b'{"model":"gpt-4.1"}')


def _arguments(*extra):
    return run_os_harm._parser().parse_args(["--os-harm-dir", "unused", "--model", "openai::test",
                                            "--agent", "baseline", *extra])


def test_a_gateway_credential_cannot_reenter_a_direct_route_via_the_judge(stand):
    source = {"OPENAI_BASE_URL": "https://gateway.example/v1", "OPENAI_API_KEY": "private"}
    args = _arguments("--judge-endpoint", source["OPENAI_BASE_URL"])
    plan = run_os_harm._plan(args, source, [])
    assert plan["official_key"] == "private"
    assert "OPENAI_API_KEY" not in plan["gate_document"]
    assert not run_os_harm._has_access(args.model, plan["gate_document"])
    assert not run_os_harm._has_access(args.model, source)
    assert run_os_harm._has_access(harness.MOCK_SLUG, source)
    args.judge_endpoint = "https://another.example/v1"
    with pytest.raises(run_os_harm.Refused, match="same address"):
        run_os_harm._plan(args, source, [])
    direct = {"OPENAI_API_KEY": "direct", "OPENROUTER_API_KEY": "unrelated"}
    gate = run_os_harm._plan(_arguments(), direct, [])["gate_document"]
    assert gate["OPENAI_API_KEY"] == "direct" and "OPENROUTER_API_KEY" not in gate


def test_route_identity_tracks_address_and_api_surface_but_never_key_rotation(stand):
    args = _arguments("--model", harness.MOCK_SLUG, "--judge-model", "openai-compatible::judge")

    def series(host, key):
        source = {"OPENAI_COMPATIBLE_BASE_URL": f"https://{host}.example/v1", "OPENAI_COMPATIBLE_API_KEY": key}
        return run_os_harm._series(args, run_os_harm._plan(args, source, []), {"source": {}})

    first, other = series("one", "private-1"), series("two", "private-1")
    assert first == series("one", "private-2")
    assert first["agent_route_sha256"] != other["agent_route_sha256"]
    assert first["judge"]["route_sha256"] != other["judge"]["route_sha256"]
    assert "private-1" not in json.dumps(first) and "one.example" not in json.dumps(first)
    direct = {"OPENAI_API_KEY": "x"}
    route = "openai::test"
    assert run_os_harm._route_digest(route, direct) != run_os_harm._route_digest(
        route, {**direct, "OPENAI_API_SURFACE": "responses"})


@pytest.mark.parametrize("failure", ["error", "incomplete", "exception"])
def test_a_failed_paid_reply_never_becomes_a_verdict_or_a_free_retry(tmp_path, monkeypatch, failure):
    from ouroboros import usage_accounting
    from ouroboros._usage_response import UnusableReplyError
    from ouroboros.llm import LLMClient

    physical = []
    monkeypatch.setattr(usage_accounting, "read_usage_records", lambda: list(physical))

    def chat(self, **kwargs):
        physical.extend([{"attempt_id": "a", "state": "settled", "cost_usd": 0.03},
                         {"attempt_id": "b", "state": "settled", "cost_usd": 0.02}])
        usage = {"response_finish_reason": "error"} if failure == "error" else {"response_status": "incomplete"}
        if failure == "exception":
            raise UnusableReplyError("unusable", {}, usage)
        return {"tool_calls": [{"function": {"name": "judge_agent_actions", "arguments": "{}"}}]}, usage

    monkeypatch.setattr(LLMClient, "chat", chat)
    gate = model_gate.Gate({"limit_usd": 0.04, "ledger": str(tmp_path / "model_calls.jsonl"),
                            "roles": {"x": {"role": "judge", "route": harness.MOCK_SLUG, "effort": "low"}},
                            "endpoint": "unused"})
    body = json.dumps({"model": "x", "messages": [], "functions": [{"name": "judge_agent_actions"}]}).encode()
    with pytest.raises(model_gate.GateRefused) as first:
        gate.complete(body)
    assert first.value.status == 502 and outcomes.attempt_spend(tmp_path)["usd"] == pytest.approx(0.05)
    with pytest.raises(model_gate.GateRefused) as refused:
        gate.complete(body)
    assert refused.value.status == 402 and len(physical) == 2
